"""前沿特性回归测试：SWA / MSA2 / Engram / DFlash / CSA2 / 配置预设。

不依赖 pytest，直接 `python tests/test_frontier_features.py` 运行。
若环境未安装 transformers，会注入最小桩以便只测试本项目代码。
"""
import sys
import os
import json
import types
import importlib.machinery
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import transformers  # noqa: F401
except ImportError:
    transformers = types.ModuleType('transformers')

    class PretrainedConfig:
        def __init__(self, **kwargs):
            pass

    class PreTrainedModel(nn.Module):
        def __init__(self, config=None):
            super().__init__()
            self.config = config

        def post_init(self):
            pass

    class GenerationMixin:
        pass

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return None

    class AutoModelForCausalLM:
        pass

    class AutoModel:
        pass

    class AutoModelForSequenceClassification:
        pass

    for _name in ('soundfile', 'librosa', 'onnxruntime', 'datasets'):
        if _name not in sys.modules:
            _mod = types.ModuleType(_name)
            _mod.__spec__ = importlib.machinery.ModuleSpec(_name, None)
            sys.modules[_name] = _mod
    _ds = sys.modules['datasets']
    _ds.load_dataset = lambda *a, **k: []
    _ds.Features = lambda *a, **k: {}
    _ds.Sequence = lambda *a, **k: None
    _ds.Value = lambda *a, **k: None

    class SiglipImageProcessor:
        pass

    class SiglipVisionModel:
        pass

    transformers.PretrainedConfig = PretrainedConfig
    transformers.PreTrainedModel = PreTrainedModel
    transformers.GenerationMixin = GenerationMixin
    transformers.AutoTokenizer = AutoTokenizer
    transformers.AutoModelForCausalLM = AutoModelForCausalLM
    transformers.AutoModel = AutoModel
    transformers.AutoModelForSequenceClassification = AutoModelForSequenceClassification
    transformers.SiglipImageProcessor = SiglipImageProcessor
    transformers.SiglipVisionModel = SiglipVisionModel
    transformers.logging = types.SimpleNamespace(
        get_logger=lambda *args: types.SimpleNamespace(set_verbosity=lambda *a: None)
    )
    sys.modules['transformers'] = transformers

    act = types.ModuleType('transformers.activations')
    act.ACT2FN = {'silu': F.silu}
    sys.modules['transformers.activations'] = act

    outputs = types.ModuleType('transformers.modeling_outputs')

    class MoeCausalLMOutputWithPast(dict):
        def __getattr__(self, key):
            return self.get(key)

    outputs.MoeCausalLMOutputWithPast = MoeCausalLMOutputWithPast
    sys.modules['transformers.modeling_outputs'] = outputs

PASS, FAIL = 0, 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f" — {detail}" if detail else ""))


from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_advanced import (
    SlidingWindowAttention, MiniMaxSparseAttentionV2, EngramConditionalMemory,
    DFlashDraftHead, SinglePassMHCConnection, HierarchicalSparseIndexer,
    MHC_CSABlock,
)

print("=" * 70)
print("  前沿特性回归测试")
print("=" * 70)

# 1. 配置预设
with open(os.path.join(ROOT, 'minimind-3', 'config_3_frontier.json'), encoding='utf-8') as f:
    preset = json.load(f)
check("预设词表与 tokenizer 一致", preset['vocab_size'] == 6400, str(preset['vocab_size']))
check("预设启用 hybrid-SWA", preset['hybrid_swa_enabled'] is True)
check("预设启用 Engram", preset['engram_enabled'] is True)

# 2. 新注意力与记忆模块
cfg = MiniMindConfig(
    hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, vocab_size=100, dropout=0.0,
    swa_window=4, msa2_kv_heads=1, msa2_block_size=4, msa2_topk_blocks=4,
    msa2_rope_dim=8, msa2_idx_heads=4, msa2_idx_dim=8, msa2_fallback_len=8,
    engram_ngrams=[2, 3], engram_hash_heads=2, engram_table_size=256,
    engram_dim=16, draft_tokens=3, csa2_pool_blocks=8, csa2_topk=4,
)
x = torch.randn(2, 12, 64)
pe = (torch.randn(12, 16), torch.randn(12, 16))
for cls, name in [(SlidingWindowAttention, 'SWA'), (MiniMaxSparseAttentionV2, 'MSA2')]:
    out, kv = cls(cfg)(x, pe, use_cache=True)
    check(f"{name} 前向形状", out.shape == x.shape, str(tuple(out.shape)))

engram = EngramConditionalMemory(cfg)
check("Engram 正常序列", engram(torch.randint(0, 100, (2, 12))).shape == x.shape)
check("Engram 单 token 输入", engram(torch.randint(0, 100, (2, 1))).shape == (2, 1, 64))

draft = DFlashDraftHead(cfg)
check("DFlash 草稿头 2D", draft(torch.randn(2, 64)).shape == (2, 3, 100))
check("DFlash 草稿头 3D", draft(torch.randn(2, 6, 64)).shape == (2, 6, 3, 100))

mhc = SinglePassMHCConnection(64, num_streams=2)
check("单遍 mHC 形状", mhc(torch.randn(2, 12, 2, 64)).shape == (2, 12, 64))

indexer = HierarchicalSparseIndexer(cfg)
q, k = torch.randn(2, 12, 4, 16), torch.randn(2, 12, 2, 16)
pool = indexer.build_pool(q, k)
selected = indexer.reindex(q, k, pool)
check("CSA2 层次索引", selected.shape == (2, 12, 4), str(tuple(selected.shape)))

cfg_mhc = MiniMindConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, vocab_size=100,
                         single_pass_mhc=True, dropout=0.0)
block = MHC_CSABlock(0, cfg_mhc, use_csa=False)
check("CSA Block 使用单遍 mHC", isinstance(block.mhc, SinglePassMHCConnection))

# 3. 主干生成与 KVCache
frontier = MiniMindConfig(**{k: v for k, v in preset.items() if k in MiniMindConfig().__dict__})
frontier.vocab_size = 100
frontier.max_position_embeddings = 256
frontier.draft_tokens = 3
torch.manual_seed(0)
model = MiniMindForCausalLM(frontier).eval()
check("预设加载 hybrid-SWA", model.config.hybrid_swa_enabled is True)
check("预设加载 Engram", model.model.engram is not None)
pattern = [type(layer.self_attn).__name__ for layer in model.model.layers]
check("首末层全局注意力", pattern[0] == 'Attention' and pattern[-1] == 'Attention', str(pattern))

prompt = torch.randint(0, 100, (1, 6))
with torch.no_grad():
    for use_draft in (False, True):
        for do_sample in (False, True):
            result = model.generate(
                prompt, max_new_tokens=5, do_sample=do_sample, use_draft=use_draft,
                temperature=1.0, top_k=0, top_p=1.0,
                return_kv=True, return_draft_stats=True,
            )
            generated = result['generated_ids'].shape[1] - prompt.shape[1]
            cache_len = result['past_kv'][0][0].shape[1]
            check(f"生成长度 draft={use_draft} sample={do_sample}", generated == 5, str(generated))
            check(f"KVCache 长度 draft={use_draft} sample={do_sample}", cache_len == 10, str(cache_len))
            check(f"草稿统计存在 draft={use_draft}", 'draft_stats' in result)

# 4. 优化器与包装器
from trainer.trainer_utils import Muon, MixedMuonAdamW, wrap_training_model

p = nn.Parameter(torch.randn(4, 4))
check("Muon ns_steps 可配置", Muon([p], ns_steps=10).param_groups[0]['ns_steps'] == 10)
check("MixedMuonAdamW ns_steps 可配置",
      MixedMuonAdamW([p], ns_steps=10).param_groups[0]['ns_steps'] == 10)
dummy_args = SimpleNamespace(gradient_checkpointing=0, use_compile=0, use_fsdp=0)
check("包装器默认路径不改模型", wrap_training_model(model, dummy_args) is model)

# 5. RAG 构造器守卫
from model import minimind_rag
minimind_rag.HAS_MINIRAG = True
try:
    minimind_rag.MiniMindRAG(embedding_func=None, llm_func=None)
    guarded = False
except ValueError:
    guarded = True
check("MiniRAG 缺少函数时显式报错", guarded)

# 6. 主线新增阶段（LoRA / DPO / 蒸馏）
from trainer.train_full_sft import dpo_loss, distillation_loss, logits_to_log_probs
from model.model_lora import apply_lora, save_lora

logits = torch.randn(2, 5, 20)
labels = torch.randint(0, 20, (2, 5))
check("logits_to_log_probs 形状", logits_to_log_probs(logits, labels).shape == (2, 5))

ref = torch.randn(4, 5)
policy = torch.randn(4, 5)
mask = torch.ones(4, 5)
check("DPO loss 有限", torch.isfinite(dpo_loss(ref, policy, mask, beta=0.1)).item() > 0)

distill_logits = torch.randn(2, 5, 20)
check("蒸馏 loss 同分布为 0",
      distillation_loss(distill_logits, distill_logits, 1.5).abs().item() < 1e-6)
check("蒸馏 loss 异分布为正",
      distillation_loss(distill_logits, distill_logits * 0.1, 1.5).item() > 0)

lora_model = MiniMindForCausalLM(MiniMindConfig(
    hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=8, vocab_size=50))
apply_lora(lora_model, rank=4)
check("apply_lora 注入旁路", any('lora' in n for n, _ in lora_model.named_parameters()))

import tempfile
with tempfile.TemporaryDirectory() as td:
    lora_path = os.path.join(td, 'adapter.pth')
    save_lora(lora_model, lora_path)
    check("save_lora 生成文件", os.path.exists(lora_path) and os.path.getsize(lora_path) > 0)

with open(os.path.join(ROOT, 'scripts', 'train_cloud.sh'), encoding='utf-8') as f:
    cloud_script = f.read()
check("一键脚本含 dpo/stage", '--stage dpo' in cloud_script)
check("一键脚本含 distill/stage", '--stage distill' in cloud_script)
check("一键脚本含 LoRA 开关", '--use_lora 1' in cloud_script)

# 7. 主线 train_epoch 三阶段小样本冒烟
import trainer.train_full_sft as tfs
from contextlib import nullcontext

tiny_cfg = MiniMindConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=8, vocab_size=50, dropout=0.0)
tiny_model = MiniMindForCausalLM(tiny_cfg)
tiny_opt = torch.optim.AdamW(tiny_model.parameters(), lr=1e-3)
tiny_scaler = torch.cuda.amp.GradScaler(enabled=False)


def setup_tfs(stage):
    tfs.args = SimpleNamespace(
        device='cpu', epochs=1, learning_rate=1e-3, accumulation_steps=1,
        grad_clip=1.0, log_interval=10000, save_interval=100000,
        stage=stage, use_lora=0, beta=0.1, distill_alpha=0.5,
        distill_temperature=1.5, save_dir='/tmp', save_weight='test',
    )
    tfs.model = tiny_model
    tfs.optimizer = tiny_opt
    tfs.scaler = tiny_scaler
    tfs.autocast_ctx = nullcontext()
    tfs.lm_config = tiny_cfg
    tfs.ref_model = MiniMindForCausalLM(tiny_cfg).eval().requires_grad_(False) if stage == 'dpo' else None
    tfs.teacher_model = MiniMindForCausalLM(tiny_cfg).eval().requires_grad_(False) if stage == 'distill' else None
    tiny_model.train()


try:
    ids = torch.randint(0, 50, (2, 8))
    labels = torch.randint(0, 50, (2, 8))
    for stage, loader in [
        ('sft', [(ids, labels)]),
        ('distill', [(ids, labels)]),
        ('dpo', [dict(
            x_chosen=ids, x_rejected=ids, y_chosen=labels, y_rejected=labels,
            mask_chosen=torch.ones_like(labels), mask_rejected=torch.ones_like(labels),
        )]),
    ]:
        setup_tfs(stage)
        before = [p.detach().clone() for p in tiny_model.parameters()]
        tfs.train_epoch(0, loader, 1)
        changed = any(not torch.equal(p, b) for p, b in zip(tiny_model.parameters(), before))
        check(f"train_epoch {stage} 可完成且参数更新", changed)
except Exception as exc:  # pragma: no cover - 冒烟失败时给出读数
    check("train_epoch 三阶段冒烟", False, repr(exc))

print("=" * 70)
print(f"  PASS: {PASS}  FAIL: {FAIL}")
print("=" * 70)
sys.exit(1 if FAIL else 0)
