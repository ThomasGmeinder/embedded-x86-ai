"""Applies the workshop's changes to stable-worldmodel's own training script.

The script (scripts/train/lewm.py of stable-worldmodel) stays the only training
script. Two things are added, both from src/franka_lewm:

1. After the model is built, every torch.nn.LayerNorm in it is replaced by an
   equivalent module (franka_lewm.layernorm.replace_layernorm), because
   torch.nn.LayerNorm returns wrong gradients on this computer's graphics
   processor.
2. The trainer also gets the workshop's callbacks
   (franka_lewm.train_hooks.training_callbacks): progress lines, and a stop
   when the loss is not a finite number.

Each place must be found exactly once; otherwise the script changed upstream
and this patch fails instead of guessing.

usage: patch_lewm_train.py <path to lewm.py>
"""

import sys

CHANGES = [
    (
        '    world_model = hydra.utils.instantiate(cfg.model)\n',
        '    world_model = hydra.utils.instantiate(cfg.model)\n'
        '    from franka_lewm.layernorm import replace_layernorm\n'
        "    print('[franka-lewm] LayerNorm modules replaced:', replace_layernorm(world_model), flush=True)\n",
    ),
    (
        '        callbacks=[save_ckpt_callback],\n',
        '        callbacks=[save_ckpt_callback, *franka_lewm_callbacks],\n',
    ),
    (
        '    trainer = pl.Trainer(\n',
        '    from franka_lewm.train_hooks import training_callbacks\n'
        '    franka_lewm_callbacks = training_callbacks(cfg, steps_per_epoch=len(train))\n'
        '    trainer = pl.Trainer(\n',
    ),
]


def patch(text: str) -> str:
    for old, new in CHANGES:
        found = text.count(old)
        if found != 1:
            raise SystemExit(f'patch_lewm_train: expected exactly one place {old!r}, found {found}')
        text = text.replace(old, new)
    return text


if __name__ == '__main__':
    path = sys.argv[1]
    with open(path) as f:
        original = f.read()
    with open(path, 'w') as f:
        f.write(patch(original))
    print(f'patch_lewm_train: {len(CHANGES)} places changed in {path}')
