import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import json
import time
import warnings
import torch
import torch.distributed as dist
import torch.nn.functional as F
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind import MiniMindConfig
from model.model_lora import apply_lora, save_lora
from dataset.lm_dataset import SFTDataset, DPODataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, create_muon_optimizer, wrap_training_model

warnings.filterwarnings('ignore')


def logits_to_log_probs(logits, labels):
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


def dpo_loss(ref_log_probs, policy_log_probs, mask, beta=0.1):
    ref_sum = (ref_log_probs * mask).sum(dim=1)
    policy_sum = (policy_log_probs * mask).sum(dim=1)
    half = ref_sum.shape[0] // 2
    logits = ((policy_sum[:half] - policy_sum[half:])
              - (ref_sum[:half] - ref_sum[half:]))
    return -F.logsigmoid(beta * logits).mean()


def distillation_loss(student_logits, teacher_logits, temperature=1.0, mask=None):
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction='none').sum(dim=-1)
    if mask is not None:
        kl = (kl * mask).sum() / mask.sum().clamp_min(1)
    else:
        kl = kl.mean()
    return kl * temperature ** 2


def train_epoch(epoch, loader, iters, start_step=0, wandb=None, metrics_log=None):
    start_time = time.time()
    last_step = start_step
    for step, batch in enumerate(loader, start=start_step + 1):
        last_step = step
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        if args.stage == 'dpo':
            x_chosen = batch['x_chosen'].to(args.device)
            x_rejected = batch['x_rejected'].to(args.device)
            y_chosen = batch['y_chosen'].to(args.device)
            y_rejected = batch['y_rejected'].to(args.device)
            mask_chosen = batch['mask_chosen'].to(args.device)
            mask_rejected = batch['mask_rejected'].to(args.device)
            x = torch.cat([x_chosen, x_rejected], dim=0)
            y = torch.cat([y_chosen, y_rejected], dim=0)
            mask = torch.cat([mask_chosen, mask_rejected], dim=0)
            with autocast_ctx:
                with torch.no_grad():
                    ref_logits = ref_model(x).logits
                ref_log_probs = logits_to_log_probs(ref_logits, y)
                res = model(x)
                policy_log_probs = logits_to_log_probs(res.logits, y)
                logits_loss = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=args.beta)
                loss = logits_loss + res.aux_loss
            loss = loss / args.accumulation_steps
        else:
            input_ids = batch[0].to(args.device)
            labels = batch[1].to(args.device)
            with autocast_ctx:
                res = model(input_ids, labels=labels)
                logits_loss = res.loss
                if args.stage == 'distill':
                    with torch.no_grad():
                        teacher_logits = teacher_model(input_ids).logits
                    s = res.logits[..., :-1, :]
                    t = teacher_logits[..., :-1, :]
                    vocab = min(s.size(-1), t.size(-1))
                    keep = labels[..., 1:] != -100
                    kl = distillation_loss(s[..., :vocab], t[..., :vocab],
                                           temperature=args.distill_temperature, mask=keep)
                    logits_loss = args.distill_alpha * logits_loss + (1 - args.distill_alpha) * kl
                loss = logits_loss + res.aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_logits_loss = logits_loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_loss = current_logits_loss + current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})
            if metrics_log is not None:
                metrics_log.append({"epoch": epoch+1, "step": step, "stage": args.stage,
                                    "loss": current_loss, "logits_loss": current_logits_loss,
                                    "aux_loss": current_aux_loss, "lr": current_lr})

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model
            while hasattr(raw_model, 'module'):
                raw_model = raw_model.module
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            if args.use_lora:
                lora_dir = os.path.join(args.save_dir, 'lora')
                os.makedirs(lora_dir, exist_ok=True)
                lora_path = os.path.join(lora_dir, f'{args.lora_name}_{lm_config.hidden_size}{moe_suffix}.pth')
                save_lora(raw_model, lora_path)
                Logger(f'LoRA adapter saved to {lora_path}')
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer,
                         epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints', scaler=scaler)
            model.train()
            del state_dict

        del batch, res, loss, logits_loss

    if last_step > start_step and last_step % args.accumulation_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind 主线训练（SFT / DPO / 蒸馏）")
    parser.add_argument('--stage', default='sft', choices=['sft', 'dpo', 'distill'],
                        help="训练阶段: sft=监督微调 | dpo=偏好对齐 | distill=知识蒸馏")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='full_sft', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="初始学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=1024, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=12, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=768, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument("--data_path", type=str, default=None, help="训练数据路径（按 stage 自动选择默认值）")
    parser.add_argument("--tool_call_ratio", type=float, default=0.0, help="SFT训练中混合工具调用样本的比例（0.0~1.0）")
    parser.add_argument("--tool_call_data_path", type=str, default="../dataset/agent_rl.jsonl", help="工具调用样本数据路径")
    parser.add_argument('--config', default=None, type=str, help="从JSON配置文件加载模型参数（优先级高于hidden_size/num_hidden_layers/use_moe）")
    parser.add_argument('--from_weight', default=None, type=str, help="学生/策略模型权重（按 stage 自动选择默认值，none=不加载）")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Full-SFT", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument('--optimizer', default='adamw', type=str, choices=['adamw', 'muon'],
                        help="优化器: adamw (默认) | muon (DeepSeek V4, NS正交归一化)")
    parser.add_argument('--ns_steps', default=5, type=int, help="Muon Newton-Schulz 迭代步数（M4 建议 10）")
    parser.add_argument('--gradient_checkpointing', default=0, type=int, choices=[0, 1],
                        help="启用梯度检查点，以时间换显存（0=否，1=是）")
    parser.add_argument('--use_fsdp', default=0, type=int, choices=[0, 1],
                        help="使用 FullyShardedDataParallel 替代 DDP（需 torchrun 启动）")
    parser.add_argument('--use_lora', default=0, type=int, choices=[0, 1],
                        help="只训练 LoRA 旁路（0=全量，1=LoRA）")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA 秩")
    parser.add_argument('--lora_name', default='lora_sft', type=str, help="LoRA adapter 保存名")
    parser.add_argument('--ref_weight', default=None, type=str, help="DPO 参考模型权重（默认同 from_weight）")
    parser.add_argument('--beta', default=0.1, type=float, help="DPO KL 系数")
    parser.add_argument('--teacher_config', default=None, type=str, help="蒸馏教师模型配置 JSON（默认同学生）")
    parser.add_argument('--teacher_weight', default=None, type=str, help="蒸馏教师模型权重（默认同 from_weight）")
    parser.add_argument('--distill_alpha', default=0.5, type=float, help="蒸馏中 CE 损失权重，总损失=alpha*CE+(1-alpha)*KL")
    parser.add_argument('--distill_temperature', default=1.5, type=float, help="蒸馏温度")
    args = parser.parse_args()

    if args.data_path is None:
        args.data_path = '../dataset/dpo.jsonl' if args.stage == 'dpo' else '../dataset/sft_combined.jsonl'
    if args.from_weight is None:
        args.from_weight = 'pretrain' if args.stage == 'sft' else 'full_sft'

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    if args.config:
        with open(args.config, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        lm_config = MiniMindConfig(**{k: v for k, v in config_dict.items() if k in MiniMindConfig().__dict__})
        Logger(f'Loaded config from {args.config}: hidden_size={lm_config.hidden_size}, num_hidden_layers={lm_config.num_hidden_layers}')
    else:
        lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
    
    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-{args.stage.upper()}-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器 ==========
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    ref_model, teacher_model = None, None
    if args.use_lora:
        apply_lora(model, rank=args.lora_rank)
        for name, param in model.named_parameters():
            param.requires_grad = 'lora' in name
        Logger(f'LoRA enabled: rank={args.lora_rank}, trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}')

    if args.stage == 'dpo':
        ref_weight = args.ref_weight or args.from_weight
        ref_model, _ = init_model(lm_config, ref_weight, device=args.device)
        ref_model.eval().requires_grad_(False)
        train_ds = DPODataset(args.data_path, tokenizer, max_length=args.max_seq_len)
        Logger(f'DPO stage: ref_weight={ref_weight}, beta={args.beta}')
    elif args.stage == 'distill':
        if args.teacher_config:
            with open(args.teacher_config, 'r', encoding='utf-8') as f:
                teacher_cfg = json.load(f)
            teacher_config = MiniMindConfig(**{k: v for k, v in teacher_cfg.items() if k in MiniMindConfig().__dict__})
        else:
            teacher_config = lm_config
        teacher_weight = args.teacher_weight or args.from_weight
        teacher_model, _ = init_model(teacher_config, teacher_weight, device=args.device)
        teacher_model.eval().requires_grad_(False)
        train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
        Logger(f'Distill stage: teacher_weight={teacher_weight}, alpha={args.distill_alpha}, temp={args.distill_temperature}')
    else:
        train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len,
                              tool_call_ratio=args.tool_call_ratio,
                              tool_call_data_path=args.tool_call_data_path)

    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == 'muon':
        optimizer = create_muon_optimizer(trainable, lr=args.learning_rate, momentum=0.95, weight_decay=0.1, ns_steps=args.ns_steps)
        Logger(f'优化器: Muon (MixedMuonAdamW), lr={args.learning_rate}')
    else:
        optimizer = optim.AdamW(trainable, lr=args.learning_rate)
    
    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. 编译和分布式包装 ==========
    model = wrap_training_model(model, args, local_rank=local_rank)
    
    # ========== 8. 开始训练 ==========
    metrics_log = []
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb, metrics_log)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb, metrics_log)
    
    # 保存训练指标
    if metrics_log and is_main_process():
        moe_suffix = '_moe' if lm_config.use_moe else ''
        metrics_path = f"../metrics/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}_{args.stage}.json"
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_log, f, indent=2, ensure_ascii=False)
        Logger(f'Metrics saved to {metrics_path}')
    
    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized(): dist.destroy_process_group()