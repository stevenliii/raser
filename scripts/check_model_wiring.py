"""CPU check, no weights: the model class train_sft.py loads has the parts it uses, and the LoRA
targets match real layers. Usage: python scripts/check_model_wiring.py models/gemma-4-12b-it"""
import re
import sys

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, 'scripts')
from train_sft import LORA_TARGETS  # noqa: E402

config = AutoConfig.from_pretrained(sys.argv[1])
with init_empty_weights():
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
print('class', type(model).__name__)
print('decoder', type(model.model).__name__, 'lm_head', type(model.get_output_embeddings()).__name__)
print('softcap', getattr(model.config.get_text_config(), 'final_logit_softcapping', None))
names = [n for n, _ in model.named_modules() if re.fullmatch(LORA_TARGETS, n)]
print('lora targets', len(names), names[:2])
leaf = sorted({n.rsplit('.', 1)[-1] for n in names})
print('target kinds', leaf)
assert names, 'LoRA targets match no modules'
from peft import LoraConfig, get_peft_model  # noqa: E402
peft_model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=LORA_TARGETS, task_type='CAUSAL_LM'))
peft_model.print_trainable_parameters()
base = peft_model.get_base_model()
print('decoder after peft', type(base.model).__name__)
print('WIRING OK')
