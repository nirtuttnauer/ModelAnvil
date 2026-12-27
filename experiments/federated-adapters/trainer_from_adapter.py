"""The shipped trainer, starting from an existing adapter instead of a new one (experiment only).

ModelAnvil's trainer refuses ``init_adapter_dir``. This wrapper takes the field out of the spec and makes
the trainer load that adapter, with a fresh optimizer, where it would have created an empty one.

    python trainer_from_adapter.py spec.json
"""
import json
import sys
from pathlib import Path

SCALE = Path(__file__).resolve().parents[2] / 'modelanvil' / 'runners' / 'training' / 'scale'


def main(argv):
    path = Path(argv[1])
    spec = json.loads(path.read_text())
    adapter = spec.pop('init_adapter_dir', None)
    path.write_text(json.dumps(spec))
    if adapter:
        import peft
        peft.get_peft_model = lambda model, config: peft.PeftModel.from_pretrained(model, adapter, is_trainable=True)
    sys.path.insert(0, str(SCALE))
    import trainer
    return trainer.main(['trainer.py', str(path)])


if __name__ == '__main__':
    sys.exit(main(sys.argv))
