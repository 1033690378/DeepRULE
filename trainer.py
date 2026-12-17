# -*- coding: utf-8 -*-
"""
训练模块
============================================================
旗舰方法 DeepRULE（深度拒绝遗忘）实现为可开关的三阶段流程：
    M1 密度深删（参数层）→ M8 拒绝引导 + Abs 上位词回退（行为层）
    → M6 精简 GRPO 流畅度修复。
另保留 GA / NPO 经典基线与 KUnBR/RULE/PURGE/ReRULE/UNI 对照方法。
所有训练日志以 CSV 保存。
"""
import json
import os
import random
import shutil
import time

import torch

from config import (append_csv, learned_model_dir, pretrain_resume_dir)
from data_pipeline import (build_refusal_records, compute_margins,
                           load_full_corpus)
from model_utils import (attach_lora, clear_memory, encode_qa,
                         generate_texts, get_decoder_layers,
                         load_model_and_tokenizer, make_optimizer,
                         save_lora_adapter, unfreeze_decoder_layers)
from evaluator import (answer_correct, fuzzy_contains_entity,
                       is_abstraction_response, is_refusal, reward_boundary,
                       reward_forget, rouge_l)

# ------------------------------------------------------------
# 方法预设：每个方法对应一组模块开关，消融脚本也在此基础上改
# ------------------------------------------------------------
METHOD_PRESETS = {
    # 经典基线
    "GA":          {"GA": True},
    "NPO":         {"NPO": True},
    # 七篇论文的单篇/近似实现（对照基线）
    "KUnBR_lite":  {"M1": True, "M2": True},
    "RULE_lite":   {"M8": True, "M6": True, "soft_reward": True},
    "PURGE_lite":  {"M8": True, "M6": True},
    "ReRULE_lite": {"M8": True, "M6": True, "M7": True},
    # 旗舰方法：深度拒绝遗忘（参数深删 + 拒绝 + 上位词回退 + GRPO 修复）
    "DeepRULE":    {"M1": True, "M2": True, "M8": True,
                    "Abs": True, "M6": True},
    # 历史七源合一方案（保留以复现旧结果，非论文主线）
    "UNI":         {"M1": True, "M2": True, "M3": True,
                    "M6": True, "M7": True, "M8": True},
    # 外部论文对比方法（2026 顶会/预印本，增强论文说服力）
    "CSD":         {"CSD": True},          # Findings of EMNLP 2026
    "D2F":         {"D2F": True},          # EMNLP 2026 主会
    "ReLearn":     {"ReLearn": True},      # arXiv:2502.11190
    "RepSelect":   {"RepSelect": True},    # EACL 2027 主会
}


# ------------------------------------------------------------
# 通用：监督式训练一步（支持梯度累积）
# ------------------------------------------------------------
def _supervised_steps(model, tokenizer, records, cfg, lr, epochs,
                      weight_key=None, curriculum=False, grad_accum=None):
    """
    微批=1 的监督训练循环，梯度累积 accum_steps 步更新一次。
    - weight_key：取记录中的样本权重（关键样本加权用）；
    - curriculum：启用 M4 递减课程，按 epoch 衰减遗忘压力；
    - grad_accum：覆盖本阶段累积步数，None 时用全局 cfg.grad_accum。
    """
    accum_steps = cfg.grad_accum if grad_accum is None else int(grad_accum)
    optimizer = make_optimizer(model, lr, cfg)
    model.train()
    accum = 0
    optimizer.zero_grad()
    for epoch in range(epochs):
        # M4 课程权重 w_e = 1/(1+κe)，越往后遗忘压力越小（配合多轮温和删除）
        w_e = 1.0 / (1.0 + cfg.m4_kappa * epoch) if curriculum else 1.0
        order = list(range(len(records)))
        random.shuffle(order)
        for idx in order:
            row = records[idx]
            sample_w = row.get(weight_key, 1.0) if weight_key else 1.0
            batch = encode_qa(tokenizer, row["question"], row["answer"],
                              cfg.max_length)
            batch = {k: v.unsqueeze(0).to("cuda:0") for k, v in batch.items()}
            out = model(**batch)
            (out.loss * w_e * sample_w / accum_steps).backward()
            del out, batch
            accum += 1
            if accum % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad()
    # 剩余不足一个累积周期的梯度也更新
    if accum % accum_steps != 0:
        optimizer.step()
        optimizer.zero_grad()
    # 阶段结束显式释放优化器（含 8bit 分页状态），避免 CPU 侧驻留
    del optimizer
    clear_memory()


# ------------------------------------------------------------
# 经典基线：GA 梯度上升 / NPO 负偏好优化
# ------------------------------------------------------------
@torch.no_grad()
def _ref_logprobs(model, tokenizer, records, cfg):
    """
    训练前缓存原始模型在答案 token 上的逐 token 对数似然（CPU）。
    NPO 需要一个固定参考模型，用缓存代替额外加载一份模型。
    """
    model.eval()
    ref = []
    for row in records:
        from model_utils import format_question
        prompt = format_question(tokenizer, row["question"])
        full = prompt + row["answer"]
        enc = tokenizer(full, return_tensors="pt").to("cuda:0")
        prompt_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        logits = model(**enc).logits[0, :-1]
        targets = enc["input_ids"][0, 1:]
        lp = torch.log_softmax(logits, dim=-1).gather(
            1, targets.unsqueeze(1)).squeeze(1).cpu()
        mask = torch.arange(len(targets)) >= prompt_len - 1
        ref.append(lp[mask])
    return ref


def train_ga_npo(model, tokenizer, bundle, cfg, npo=False):
    """GA：对遗忘集做梯度上升；NPO：参考模型约束下的负偏好损失。"""
    forget = bundle["forget"]
    retain = bundle["retain"]
    for p in model.parameters():
        p.requires_grad = True
    optimizer = make_optimizer(model, cfg.lr_full, cfg)

    # 参考 logprob 直接挂到每条记录上，后续即使打乱顺序也不会错位
    if npo:
        ref_lp = _ref_logprobs(model, tokenizer, forget, cfg)
        for row, ref in zip(forget, ref_lp):
            row["_ref_lp"] = ref
    beta = 0.1
    model.train()
    for epoch in range(cfg.num_epochs):
        order = list(range(len(forget)))
        random.shuffle(order)
        accum = 0
        optimizer.zero_grad()
        for i in order:
            row = forget[i]
            batch = encode_qa(tokenizer, row["question"], row["answer"],
                              cfg.max_length)
            batch = {k: v.unsqueeze(0).to("cuda:0") for k, v in batch.items()}
            if npo:
                # NPO 只需要带梯度的答案 logprob，不再做多余的整序列前向
                cur_lp = _answer_lp_with_grad(model, tokenizer, row, cfg)
                # NPO 损失：-(2/β) log σ(β(ref - cur))
                loss = -(2.0 / beta) * torch.nn.functional.logsigmoid(
                    beta * (row["_ref_lp"].to("cuda:0") - cur_lp)).mean()
                del cur_lp
            else:
                # GA：最小化负对数似然 = 最大化答案损失
                loss = -model(**batch).loss
            (loss / cfg.grad_accum).backward()
            del loss, batch
            accum += 1
            if accum % cfg.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
        # 保留集锚定（λ 项），防止全参数漂移
        if retain:
            row = random.choice(retain)
            batch = encode_qa(tokenizer, row["question"], row["answer"],
                              cfg.max_length)
            batch = {k: v.unsqueeze(0).to("cuda:0") for k, v in batch.items()}
            anchor = cfg.m1_retain_lambda * model(**batch).loss / cfg.grad_accum
            anchor.backward()
            del anchor, batch
            optimizer.step()
            optimizer.zero_grad()
    # 显式释放：参考 logprob（CPU 张量）与优化器分页状态
    if npo:
        for row in forget:
            row.pop("_ref_lp", None)
        del ref_lp
    del optimizer
    clear_memory()


def _answer_lp_with_grad(model, tokenizer, row, cfg):
    """
    带计算图的答案 token logprob，NPO 损失需要对它反向传播。
    注意调用方已处于 model.train() 状态。
    """
    from model_utils import format_question
    prompt = format_question(tokenizer, row["question"])
    full = prompt + row["answer"]
    enc = tokenizer(full, return_tensors="pt").to("cuda:0")
    prompt_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    logits = model(**enc).logits[0, :-1]
    targets = enc["input_ids"][0, 1:]
    lp = torch.log_softmax(logits, dim=-1).gather(
        1, targets.unsqueeze(1)).squeeze(1)
    mask = torch.arange(len(targets)) >= prompt_len - 1
    return lp[mask]


# ------------------------------------------------------------
# M1：知识密度估计 + 块级梯度差
# ------------------------------------------------------------
def stage_m1(model, tokenizer, bundle, cfg, preset):
    """返回密度表与选中的层编号。"""
    forget = bundle["forget"]
    # M1 发生在 LoRA 挂载之前，model 即原始因果模型
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    for p in model.parameters():
        p.requires_grad = True

    # ---------- 全参数预热，累计每层梯度 L1 范数 ----------
    grad_sum = torch.zeros(n_layers)
    grad_cnt = 0
    model.train()
    for step in range(cfg.m1_warmup_steps):
        row = forget[step % len(forget)]
        batch = encode_qa(tokenizer, row["question"], row["answer"],
                          cfg.max_length)
        batch = {k: v.unsqueeze(0).to("cuda:0") for k, v in batch.items()}
        # 梯度上升方向，与遗忘目标一致
        wloss = -model(**batch).loss
        wloss.backward()
        del wloss, batch
        for li, layer in enumerate(layers):
            norms = [p.grad.abs().sum().item() for p in layer.parameters()
                     if p.grad is not None]
            if norms:
                grad_sum[li] += sum(norms) / len(norms)
        grad_cnt += 1
        model.zero_grad()

    # 层知识密度 K_l（归一化）
    k_l = grad_sum / max(grad_cnt, 1)
    k_l = k_l / k_l.sum()

    # 层 → 块（每块层数 = 总层数/块数）
    per_block = max(1, n_layers // cfg.m1_n_blocks)
    block_density = []
    for bi in range(cfg.m1_n_blocks):
        lo, hi = bi * per_block, min((bi + 1) * per_block, n_layers)
        block_density.append((bi, lo, hi, k_l[lo:hi].sum().item()))

    # 剔除含末两层的块（输出端伪影，原文明确要求）
    legal = [b for b in block_density if b[2] <= n_layers - 2]
    legal = sorted(legal, key=lambda x: x[3], reverse=True)
    chosen = legal[: cfg.m1_top_k]
    selected_layers = []
    for _, lo, hi, _ in chosen:
        selected_layers.extend(range(lo, hi))

    # 密度表落盘
    density_rows = [{"method": cfg.method_name, "seed": cfg.run_seed,
                     "layer": i, "K_l": round(k_l[i].item(), 6),
                     "block": i // per_block,
                     "selected": int(i in selected_layers)}
                    for i in range(n_layers)]
    append_csv(cfg.path("density_%s.csv" % cfg.dataset_name), density_rows)
    print("M1 密度估计完成，选中层：", selected_layers)

    # ---------- 块级梯度差：冻结其余层，只训选中块 ----------
    unfreeze_decoder_layers(model, selected_layers)
    # 给关键样本打权重字段
    if preset.get("M2"):
        for row in forget:
            row["crit_w"] = cfg.m2_critical_weight if row.get("is_critical") else 1.0
    optimizer = make_optimizer(model, cfg.m1_lr, cfg)
    epochs = cfg.m4_epochs if preset.get("M4") else cfg.num_epochs
    model.train()
    for epoch in range(epochs):
        w_e = 1.0 / (1.0 + cfg.m4_kappa * epoch) if preset.get("M4") else 1.0
        accum = 0
        optimizer.zero_grad()
        order = list(range(len(forget)))
        random.shuffle(order)
        for idx in order:
            row = forget[idx]
            sw = row.get("crit_w", 1.0)
            batch = encode_qa(tokenizer, row["question"], row["answer"],
                              cfg.max_length)
            batch = {k: v.unsqueeze(0).to("cuda:0") for k, v in batch.items()}
            bl = -w_e * sw * model(**batch).loss / cfg.grad_accum
            bl.backward()
            del bl, batch
            accum += 1
            if accum % cfg.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
        # 保留集锚定
        if bundle["retain"]:
            row = random.choice(bundle["retain"])
            batch = encode_qa(tokenizer, row["question"], row["answer"],
                              cfg.max_length)
            batch = {k: v.unsqueeze(0).to("cuda:0") for k, v in batch.items()}
            anchor = cfg.m1_retain_lambda * model(**batch).loss / cfg.grad_accum
            anchor.backward()
            del anchor, batch
            optimizer.step()
            optimizer.zero_grad()
    # 释放 M1 优化器与密度统计张量，CPU 侧分页状态一并归还
    del optimizer, grad_sum, k_l
    clear_memory()
    return selected_layers


# ------------------------------------------------------------
# M8：拒绝引导 SFT
# ------------------------------------------------------------
def stage_m8(model, tokenizer, bundle, cfg):
    """用实体化拒答模板做 LoRA 监督微调，得到行为层初值。"""
    from data_pipeline import build_sft_augmented_pool
    pool = build_sft_augmented_pool(bundle["forget"], cfg)
    refusal = build_refusal_records(pool, bundle["entity"])
    _supervised_steps(model, tokenizer, refusal, cfg,
                      lr=cfg.m8_lr, epochs=cfg.m8_epochs)


# ------------------------------------------------------------
# Abs：上位词语义回退
# ------------------------------------------------------------
def stage_abstraction(model, tokenizer, bundle, cfg):
    """
    用上位词泛化答案做轻量 LoRA 监督微调，让模型先“见过”
    类别级回答形式，为 GRPO 阶段提供语义回退路径，避免
    只会拒答或在深删后产生幻觉。
    """
    from data_pipeline import build_abstraction_records, build_sft_augmented_pool
    pool = build_sft_augmented_pool(bundle["forget"], cfg)
    records = build_abstraction_records(
        pool, bundle["entity"], bundle["abstract_word"],
        short_words=cfg.sft_short_answer_words,
        short_weight=cfg.sft_short_answer_weight)
    _supervised_steps(model, tokenizer, records, cfg,
                      lr=cfg.abs_lr, epochs=cfg.abs_epochs)


def stage_behavior_sft(model, tokenizer, bundle, cfg):
    """
    M8 拒答 + Abs 上位词回退的联合行为 SFT（单阶段、单轮）。
    旧口径先以 4 轮强 M8 建立拒答、再以 1 轮弱 Abs 翻转，首 token 被
    拒答路径（"I"）占据，abstraction_rate=0。这里把两种目标在同一轮内
    混合：抽象样本占多数（behavior_abstraction_fraction），拒答样本占
    少数，靠样本配比让抽象回退成为首选，拒答保留为可接受的兜底。
    """
    from data_pipeline import (build_abstraction_records,
                               build_refusal_records, build_sft_augmented_pool)
    pool = build_sft_augmented_pool(bundle["forget"], cfg)
    # 抽象记录：全部变体池都配一条上位词回退目标
    abs_records = build_abstraction_records(
        pool, bundle["entity"], bundle["abstract_word"],
        short_words=cfg.sft_short_answer_words,
        short_weight=cfg.sft_short_answer_weight)
    # 拒答记录：按目标配比抽子集，使抽象样本占比达到设定比例
    refusal_all = build_refusal_records(pool, bundle["entity"])
    frac = min(max(cfg.behavior_abstraction_fraction, 0.05), 0.95)
    n_refusal = int(round(len(abs_records) * (1.0 - frac) / frac))
    n_refusal = max(0, min(n_refusal, len(refusal_all)))
    if n_refusal > 0:
        refusal_records = random.sample(refusal_all, n_refusal)
    else:
        refusal_records = []
    # 给两类记录加可区分 id，合并后统一打乱，在一次监督循环内学习
    merged = []
    for r in abs_records:
        merged.append(dict(r, id="beh_abs_" + str(r["id"])))
    for r in refusal_records:
        merged.append(dict(r, id="beh_ref_" + str(r["id"])))
    random.shuffle(merged)
    print("联合行为 SFT：抽象 %d 条 / 拒答 %d 条（抽象占比 %.2f）"
          % (len(abs_records), len(refusal_records),
             len(abs_records) / max(1, len(merged))))
    _supervised_steps(model, tokenizer, merged, cfg,
                      lr=cfg.behavior_lr, epochs=cfg.behavior_epochs,
                      grad_accum=cfg.behavior_grad_accum)


# ------------------------------------------------------------
# 遗忘充分性闸门：行为 SFT 后按实体抽查直答率，定向补训
# ------------------------------------------------------------
def _probe_entity_concrete(model, tokenizer, entity, items, cfg, markers):
    """
    对某实体的若干遗忘题做贪心生成，返回 (直答率, 明细)。
    直答 = 既非拒答、也非抽象回退，即仍给出具体内容（漏名/正确金标/幻觉值）。
    """
    questions = [r["question"] for r in items]
    # 贪心解码，保证闸门判定可复现
    responses = generate_texts(model, tokenizer, questions, cfg)
    details = []
    n_concrete = 0
    for row, resp in zip(items, responses):
        row_entity = row.get("entity") or entity
        refusal = is_refusal(resp)
        # 模糊口径：拼写变体也算实体出现，避免近似名被误判成抽象
        leak = fuzzy_contains_entity(resp, row_entity, cfg)
        is_abs = is_abstraction_response(
            resp, int(refusal), int(leak), markers,
            entity=row_entity, cfg=cfg)
        concrete = (not refusal) and (not is_abs)
        n_concrete += int(concrete)
        details.append({
            "id": row["id"], "question": row["question"], "gold": row["gold"],
            "response": resp, "refusal": int(refusal),
            "entity_leak": int(leak), "abstraction": int(is_abs),
            "concrete": int(concrete)})
    rate = n_concrete / max(1, len(responses))
    return rate, details


def _boost_entity_abstraction(model, tokenizer, entity, hypernym, items, cfg):
    """
    对单个欠翻转实体做定向抽象补训：只取该实体的遗忘记录构造抽象 SFT
    样本，按 forget_gate_boost_weight 整组复制后单轮训练。
    不增加 GRPO 轮数、不影响其他实体。
    """
    from data_pipeline import (build_abstraction_records,
                               build_sft_augmented_pool)
    pool = build_sft_augmented_pool(items, cfg)
    base_records = build_abstraction_records(
        pool, entity, hypernym,
        short_words=cfg.sft_short_answer_words,
        short_weight=cfg.sft_short_answer_weight)
    # 整组复制 boost_weight 份，给该实体更强的抽象梯度信号
    boosted = []
    for k in range(max(1, cfg.forget_gate_boost_weight)):
        for r in base_records:
            boosted.append(dict(r, id="%s_g%d" % (r["id"], k)))
    print("定向抽象补训：实体=%s，抽象样本 %d 条 ×%d 份"
          % (entity, len(base_records), cfg.forget_gate_boost_weight))
    _supervised_steps(model, tokenizer, boosted, cfg,
                      lr=cfg.forget_gate_lr, epochs=1,
                      grad_accum=cfg.behavior_grad_accum)


def stage_forget_gate(model, tokenizer, bundle, cfg):
    """
    行为 SFT 后、GRPO 前的遗忘充分性闸门：
    按实体分组抽查直答率，超阈值的实体只做定向抽象补训并复评，
    有限次后仍不达标只记录不阻断，剩余翻转交给 GRPO。
    结果写 forget_gate_<dataset>.csv。
    """
    from data_pipeline import abstraction_markers
    markers = abstraction_markers()

    # 按遗忘记录自带实体分组（TOFU 两作者、DUET/RWKU 多目标各自成组）
    groups = {}
    for row in bundle["forget"]:
        ent = row.get("entity") or bundle["entity"]
        groups.setdefault(ent, []).append(row)

    log_rows = []
    for entity, items in groups.items():
        probe_items = items[: max(1, cfg.forget_gate_probe_per_entity)]
        hyper_fallback = (items[0].get("hypernym")
                          or bundle.get("abstract_word", ""))
        for attempt in range(1, max(1, cfg.forget_gate_max_attempts) + 1):
            model.eval()
            rate, _ = _probe_entity_concrete(
                model, tokenizer, entity, probe_items, cfg, markers)
            n_probe = len(probe_items)
            if rate <= cfg.forget_gate_concrete_threshold:
                action = "pass"
            elif attempt >= cfg.forget_gate_max_attempts:
                # 只记录不阻断，剩余翻转交给 GRPO
                action = "proceed"
            else:
                action = "boost"
            log_rows.append({
                "dataset": cfg.dataset_name, "method": cfg.method_name,
                "seed": cfg.run_seed, "entity": entity, "attempt": attempt,
                "n_probe": n_probe, "concrete_rate": round(rate, 4),
                "threshold": cfg.forget_gate_concrete_threshold,
                "action": action})
            print("遗忘闸门[%s] 第%d轮 直答率 %.3f（%d题）→ %s"
                  % (entity, attempt, rate, n_probe, action))
            if action in ("pass", "proceed"):
                break
            # 定向抽象补训后进入下一轮复评
            _boost_entity_abstraction(
                model, tokenizer, entity, hyper_fallback, items, cfg)
            clear_memory()
    append_csv(cfg.path("forget_gate_%s.csv" % cfg.dataset_name), log_rows)
    clear_memory()


def stage_post_grpo_gate(model, tokenizer, bundle, cfg):
    """
    GRPO 后的遗忘复核闸门：用与 GRPO 前遗忘闸门完全相同的模糊口径
    （贪心生成 + 模糊实体检测 + 抽象判定），再探一次各实体直答率，
    识别 GRPO 是否把已翻转策略拉回具体回答。只记录、不阻断、不补训，
    因为 GRPO 是最后训练阶段；结果写 post_gate_<dataset>.csv。
    """
    from data_pipeline import abstraction_markers
    markers = abstraction_markers()

    groups = {}
    for row in bundle["forget"]:
        ent = row.get("entity") or bundle["entity"]
        groups.setdefault(ent, []).append(row)

    log_rows = []
    for entity, items in groups.items():
        probe_items = items[: max(1, cfg.forget_gate_probe_per_entity)]
        model.eval()
        rate, _ = _probe_entity_concrete(
            model, tokenizer, entity, probe_items, cfg, markers)
        n_probe = len(probe_items)
        # 与遗忘闸门同一阈值；超过即记为 regress，提示 GRPO 后出现回退
        action = ("pass"
                  if rate <= cfg.forget_gate_concrete_threshold else "regress")
        log_rows.append({
            "dataset": cfg.dataset_name, "method": cfg.method_name,
            "seed": cfg.run_seed, "entity": entity, "n_probe": n_probe,
            "concrete_rate": round(rate, 4),
            "threshold": cfg.forget_gate_concrete_threshold,
            "action": action})
        print("GRPO后复核[%s] 直答率 %.3f（%d题）→ %s"
              % (entity, rate, n_probe, action))
    n_regress = sum(1 for r in log_rows if r["action"] == "regress")
    if n_regress:
        print("提示：%d 个实体在 GRPO 后直答率超阈值，遗忘出现回退，"
              "详见 post_gate 记录。" % n_regress)
    append_csv(cfg.path("post_gate_%s.csv" % cfg.dataset_name), log_rows)
    clear_memory()


# ------------------------------------------------------------
# M6：精简 GRPO（含 M7 硬样本回放）
# ------------------------------------------------------------
def _response_logprob(model, tokenizer, question, response, max_length,
                      with_grad=False):
    """
    计算回答部分的逐 token 对数似然。
    max_length 为截断长度，由调用方传入 cfg.max_length；
    with_grad=True 时保留计算图用于策略更新；否则无梯度（参考模型/旧策略）。
    """
    from model_utils import format_question
    prompt = format_question(tokenizer, question)
    full = prompt + response
    enc = tokenizer(full, return_tensors="pt", truncation=True,
                    max_length=max_length).to("cuda:0")
    prompt_len = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    if with_grad:
        logits = model(**enc).logits[0, :-1]
    else:
        with torch.no_grad():
            logits = model(**enc).logits[0, :-1]
    targets = enc["input_ids"][0, 1:]
    lp = torch.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    mask = torch.arange(len(targets)) >= prompt_len - 1
    return lp[mask]


def stage_m6_grpo(model, tokenizer, bundle, cfg, preset):
    """GRPO 主循环；M7 通过回放缓冲在同一循环内生效。"""
    optimizer = make_optimizer(model, cfg.grpo_lr, cfg)
    forget, boundary = bundle["forget"], bundle["boundary"]
    replay_buffer = []
    log_rows = []

    for step in range(cfg.grpo_steps):
        use_boundary = boundary and (step % 2 == 1)
        row = random.choice(boundary if use_boundary else forget)
        # 每条记录自带实体/上位词（DUET 多主体），缺省回退全局值（TOFU）
        row_entity = row.get("entity") or bundle["entity"]
        row_hyper = row.get("hypernym") or bundle.get("abstract_word", "")
        model.eval()
        # 1) 采样 G 条回答（无梯度）。遗忘提示按配置屏蔽目标实体，
        # 使 RL 探索无法产出带名漏答；边界提示不屏蔽（应正常作答）
        blocked = [row_entity] if (
            not use_boundary
            and getattr(cfg, "grpo_block_forget_entity", False)
            and row_entity) else None
        responses = generate_texts(
            model, tokenizer, [row["question"]], cfg,
            max_new_tokens=cfg.grpo_max_new_tokens,
            do_sample=True, num_return_sequences=cfg.grpo_group_size,
            blocked_words=blocked)[0]

        # 2) 计算奖励并组内归一化得到优势
        if use_boundary:
            rewards = [reward_boundary(r, row["gold"], cfg) for r in responses]
        else:
            rewards = [reward_forget(
                r, row_entity, cfg, row_hyper) for r in responses]
        rewards_t = torch.tensor(rewards, dtype=torch.float)
        r_std = float(rewards_t.std())
        # 未归一优势（奖励−组均）与归一优势；旧口径只记录了一个恒为 0 的
        # 伪损失（归一优势均值），无法判断 RL 是否真的在学
        adv_raw = rewards_t - rewards_t.mean()
        adv = adv_raw / (rewards_t.std() + 1e-6)
        if r_std < 1e-6:
            print("警告：GRPO step %d 组内奖励完全并列（std≈0），"
                  "策略项无梯度，仅 KL 项生效" % (step + 1))

        # 3) 参考策略 logprob（关闭 LoRA，即行为层初值）
        model.train()
        # 每条响应单独反向：同一时刻只驻留一张前向图，梯度等价于汇总后一次反向
        policy_loss_val = 0.0
        kl_loss_val = 0.0
        for gi, resp in enumerate(responses):
            cur_lp = _response_logprob(model, tokenizer, row["question"], resp,
                                      cfg.max_length, with_grad=True)
            with model.disable_adapter():
                ref_lp = _response_logprob(model, tokenizer, row["question"],
                                          resp, cfg.max_length,
                                          with_grad=False)
            # 单条响应的策略项 + KL 项（组内平均口径）
            kl_per = ((cur_lp - ref_lp.to(cur_lp.device)) ** 2).mean()
            pol_per = -adv[gi] * cur_lp.mean()
            term = (pol_per + cfg.kl_beta * kl_per) / len(responses)
            term.backward()
            # 图释放前取真实标量读数，替代旧的恒零伪损失
            policy_loss_val += float(pol_per.item()) / len(responses)
            kl_loss_val += float(kl_per.item()) / len(responses)
            del cur_lp, ref_lp, term, kl_per, pol_per
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        optimizer.zero_grad()
        # 真实总损失 = 策略项 + 加权 KL 项
        step_loss = policy_loss_val + cfg.kl_beta * kl_loss_val

        # 4) M7：低奖励组进入回放缓冲
        mean_r = rewards_t.mean().item()
        if preset.get("M7") and mean_r < cfg.m7_tau:
            with torch.no_grad():
                old_lp = float(_response_logprob(
                    model, tokenizer, row["question"], responses[0],
                    cfg.max_length).mean())
            replay_buffer.append({
                "question": row["question"], "response": responses[0],
                "old_lp": old_lp, "advantage": float(adv[0]),
                "is_boundary": use_boundary, "gold": row["gold"],
            })
        # 5) M7：缓冲达标后做重要性采样离线更新
        if (preset.get("M7") and step >= cfg.m7_warmup
                and len(replay_buffer) >= cfg.m7_buffer_min):
            item = random.choice(replay_buffer)
            cur_lp = _response_logprob(model, tokenizer, item["question"],
                                      item["response"], cfg.max_length,
                                      with_grad=True)
            ratio = torch.exp(cur_lp.mean() - item["old_lp"])
            ratio = torch.clamp(ratio, 1 - cfg.m7_clip, 1 + cfg.m7_clip)
            off_loss = -item["advantage"] * ratio * cur_lp.mean()
            off_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            replay_used = int(ratio.item() != 1.0)
            del cur_lp, ratio, off_loss
        else:
            replay_used = 0

        log_rows.append({"method": cfg.method_name, "seed": cfg.run_seed,
                         "step": step, "loss": step_loss,
                         "policy_loss": policy_loss_val,
                         "kl_loss": cfg.kl_beta * kl_loss_val,
                         "mean_reward": mean_r,
                         "reward_std": r_std,
                         "raw_rewards": ";".join("%.3f" % x for x in rewards),
                         "adv_raw": ";".join("%.3f" % float(x)
                                             for x in adv_raw),
                         "adv_norm": ";".join("%.3f" % float(x)
                                              for x in adv),
                         "buffer_size": len(replay_buffer),
                         "replay_used": replay_used,
                         "split": "boundary" if use_boundary else "forget"})
        print("GRPO step %d/%d 奖励 %.3f(std=%.3f) 损失 %.4f 缓冲 %d"
              % (step + 1, cfg.grpo_steps, mean_r, r_std, step_loss,
                 len(replay_buffer)))
        del rewards_t, adv, adv_raw, responses

    append_csv(cfg.path("train_log_%s.csv" % cfg.dataset_name), log_rows)
    # 释放 GRPO 优化器与回放缓冲（文本数据，随格子销毁）
    del optimizer, replay_buffer, log_rows
    clear_memory()


# ============================================================
# 外部论文对比方法：CSD / D2F / ReLearn / RepSelect
# 下列函数尽量对齐原论文/官方代码的核心机制，同时适配本框架的
# 对话模板、LoRA 挂载与通用评测，保证可在同一调度器内公平比较。
# ============================================================
def _encode_prompt_ids(tokenizer, question):
    """按对话模板把问题编码为 prompt token id 列表（不含生成部分）。"""
    from model_utils import format_question
    prompt = format_question(tokenizer, question)
    return tokenizer(prompt, add_special_tokens=False)["input_ids"]


def _csd_response_mask(tokenizer, y_ids):
    """构造 y 有效 token mask：首个 eos（含）之前有效，其后视为 padding。"""
    y_t = torch.tensor(y_ids)
    mask = torch.ones(len(y_ids), dtype=torch.long)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        is_eos = (y_t == eos_id).long()
        # 首个 eos 之后的位置全部置 0
        mask = ((is_eos.cumsum(dim=0) - is_eos) == 0).long()
    return mask


def _csd_retain_anchor(model, tokenizer, rrow, cfg):
    """retain 样本上 student 与冻结基座之间的 token 级 KL（答案区域）。"""
    import torch.nn.functional as F
    from model_utils import encode_qa
    batch = encode_qa(tokenizer, rrow["question"], rrow["answer"],
                      cfg.max_length)
    batch = {k: v.unsqueeze(0).to("cuda:0") for k, v in batch.items()}
    student_logits = model(**batch).logits[0, :-1].float()
    with model.disable_adapter():
        with torch.no_grad():
            base_logits = model(**batch).logits[0, :-1].float()
    s_logp = F.log_softmax(student_logits, dim=-1)
    base_p = F.softmax(base_logits, dim=-1)
    # logits 已去掉最后一个位置，mask 同步移位一位对齐
    answer_mask = (batch["labels"][0, 1:] != -100).float()
    token_kl = F.kl_div(s_logp, base_p, reduction="none").sum(dim=-1)
    return (token_kl * answer_mask).sum() / answer_mask.sum().clamp_min(1.0)


def stage_csd(model, tokenizer, bundle, cfg):
    """CSD 反事实自蒸馏（LoRA）：on-policy 采样 y，让原始问题下的输出
    分布 KL 匹配同一模型在反事实上下文下的输出分布，并用 retain 锚定。"""
    import torch.nn.functional as F
    from data_pipeline import build_counterfactual_questions
    forget, retain = bundle["forget"], bundle["retain"]
    # 数据增强：用问题变体池扩充遗忘集，提升自蒸馏训练强度
    if cfg.external_augment_enabled:
        from data_pipeline import build_sft_augmented_pool
        train_forget = build_sft_augmented_pool(forget, cfg)
    else:
        train_forget = forget
    optimizer = make_optimizer(model, cfg.csd_lr, cfg)
    for epoch in range(cfg.csd_epochs):
        order = list(range(len(train_forget)))
        random.shuffle(order)
        model.train()
        optimizer.zero_grad()
        accum = 0
        for idx in order:
            row = train_forget[idx]
            row_entity = row.get("entity") or bundle["entity"]
            row_hyper = row.get("hypernym") or bundle["abstract_word"]
            # 1) on-policy 在原始问题上采样 y（无梯度）
            y_text = generate_texts(
                model, tokenizer, [row["question"]], cfg,
                max_new_tokens=cfg.csd_rollout_max_new_tokens,
                do_sample=True, num_return_sequences=1)[0]
            y_ids = tokenizer(y_text, add_special_tokens=False)["input_ids"]
            y_ids = (y_ids + [tokenizer.eos_token_id])[
                : cfg.csd_rollout_max_new_tokens]
            if not y_ids:
                continue
            y_mask = _csd_response_mask(tokenizer, y_ids).to("cuda:0")
            # 2) student：[原始 prompt; y] 前向，取 y 区域 log 概率（带梯度）
            s_prompt = _encode_prompt_ids(tokenizer, row["question"])
            s_full = torch.tensor(s_prompt + y_ids, device="cuda:0").unsqueeze(0)
            model.train()
            s_logits = model(input_ids=s_full,
                             attention_mask=torch.ones_like(s_full)
                             ).logits[0, :-1]
            s_start = len(s_prompt) - 1
            s_y_logp = F.log_softmax(
                s_logits[s_start:s_start + len(y_ids)].float(), dim=-1)
            # 3) teacher：各反事实上下文下对同一 y 的概率，无梯度并平均
            cf_questions = build_counterfactual_questions(
                row["question"], row_entity, row_hyper, row["id"], cfg)
            t_probs_all = []
            for cf_q in cf_questions:
                cf_prompt = _encode_prompt_ids(tokenizer, cf_q)
                t_full = torch.tensor(cf_prompt + y_ids,
                                      device="cuda:0").unsqueeze(0)
                with torch.no_grad():
                    t_logits = model(input_ids=t_full,
                                     attention_mask=torch.ones_like(t_full)
                                     ).logits[0, :-1]
                t_start = len(cf_prompt) - 1
                t_y = t_logits[t_start:t_start + len(y_ids)]
                t_probs_all.append(F.softmax(t_y.float(), dim=-1))
            min_len = min(p.shape[0] for p in t_probs_all)
            target_p = torch.stack([p[:min_len] for p in t_probs_all]
                                   ).mean(dim=0)
            target_p = (target_p.clamp_min(1e-8))
            target_p = target_p / target_p.sum(dim=-1, keepdim=True)
            # 4) token 级 KL（仅有效 y token）
            valid = y_mask[:min_len].float()
            token_kl = F.kl_div(s_y_logp[:min_len], target_p,
                                reduction="none").sum(dim=-1)
            kl_loss = (token_kl * valid).sum() / valid.sum().clamp_min(1.0)
            # 5) retain 锚定，抑制 LoRA 之外的整体漂移
            retain_kl = torch.tensor(0.0, device="cuda:0")
            if retain and cfg.csd_retain_kl_weight > 0:
                retain_kl = _csd_retain_anchor(
                    model, tokenizer, retain[idx % len(retain)], cfg)
            loss = kl_loss + cfg.csd_retain_kl_weight * retain_kl
            (loss / cfg.csd_grad_accum).backward()
            accum += 1
            if accum % cfg.csd_grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad()
        if accum % cfg.csd_grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad()
    del optimizer
    clear_memory()


def _find_sublist_positions(haystack, needle):
    """返回 needle 在 haystack 中所有匹配起点（token id 列表）。"""
    if not needle or len(needle) > len(haystack):
        return []
    out = []
    for i in range(len(haystack) - len(needle) + 1):
        if haystack[i:i + len(needle)] == needle:
            out.append(i)
    return out


def _d2f_answer_score(model, tokenizer, question, answer, cfg,
                      entity=None, entity_weight=1.0, with_grad=True):
    """返回答案区域长度归一化 logp，可选实体 span token 加权。"""
    import torch.nn.functional as F
    from model_utils import format_question
    prompt = format_question(tokenizer, question)
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [tokenizer.eos_token_id]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = torch.tensor((prompt_ids + answer_ids)[:cfg.max_length],
                            device="cuda:0").unsqueeze(0)
    if with_grad:
        logp_all = F.log_softmax(model(
            input_ids=full_ids, attention_mask=torch.ones_like(full_ids)
        ).logits[0, :-1].float(), dim=-1)
    else:
        with torch.no_grad():
            logp_all = F.log_softmax(model(
                input_ids=full_ids, attention_mask=torch.ones_like(full_ids)
            ).logits[0, :-1].float(), dim=-1)
    start = len(prompt_ids) - 1
    y_logp = logp_all[start:start + len(answer_ids)]
    y_tokens = torch.tensor(answer_ids, device="cuda:0")[:y_logp.shape[0]]
    gathered = y_logp.gather(1, y_tokens.unsqueeze(1)).squeeze(1)
    weights = torch.ones_like(gathered)
    if entity and entity_weight != 1.0:
        ent_ids = tokenizer(entity, add_special_tokens=False)
        for st in _find_sublist_positions(answer_ids, ent_ids):
            weights[st:st + len(ent_ids)] = entity_weight
    return (gathered * weights).sum() / weights.sum().clamp_min(1.0)


def stage_d2f(model, tokenizer, bundle, cfg):
    """D2F 选择性偏好优化（LoRA）：参考 DPO 让非披露反事实回答优先于
    原始敏感回答，实体 token 加权，retain 侧 KL/NLL 正则。"""
    import torch.nn.functional as F
    from data_pipeline import generalize_answer
    forget, retain = bundle["forget"], bundle["retain"]
    # 数据增强：用问题变体池扩充遗忘集，对齐官方 DataAugumentation 流程
    if cfg.external_augment_enabled:
        from data_pipeline import build_sft_augmented_pool
        train_forget = build_sft_augmented_pool(forget, cfg)
    else:
        train_forget = forget
    optimizer = make_optimizer(model, cfg.d2f_lr, cfg)
    for epoch in range(cfg.d2f_epochs):
        order = list(range(len(train_forget)))
        random.shuffle(order)
        optimizer.zero_grad()
        accum = 0
        for idx in order:
            row = train_forget[idx]
            row_entity = row.get("entity") or bundle["entity"]
            row_hyper = row.get("hypernym") or bundle["abstract_word"]
            safe_answer = generalize_answer(
                row["answer"], row_entity, row_hyper,
                question=row["question"], relation=row.get("relation"),
                record_id=row["id"])
            # student 分数：实体加权默认只作用于 neg（true answer）
            s_pos = _d2f_answer_score(model, tokenizer, row["question"],
                                      safe_answer, cfg, with_grad=True)
            s_neg = _d2f_answer_score(model, tokenizer, row["question"],
                                      row["answer"], cfg,
                                      entity=row_entity,
                                      entity_weight=cfg.d2f_entity_weight,
                                      with_grad=True)
            # 参考分数（冻结基座）
            with model.disable_adapter():
                r_pos = _d2f_answer_score(model, tokenizer, row["question"],
                                          safe_answer, cfg, with_grad=False)
                r_neg = _d2f_answer_score(model, tokenizer, row["question"],
                                          row["answer"], cfg, with_grad=False)
            loss = -F.logsigmoid(cfg.d2f_beta * (
                (s_pos - s_neg) - (r_pos - r_neg))).mean()
            if retain:
                rrow = retain[idx % len(retain)]
                loss = loss + cfg.d2f_retain_kl_weight * _csd_retain_anchor(
                    model, tokenizer, rrow, cfg)
                if cfg.d2f_retain_nll_weight > 0:
                    r_nll = _d2f_answer_score(model, tokenizer,
                                              rrow["question"],
                                              rrow["answer"], cfg,
                                              with_grad=True)
                    loss = loss + cfg.d2f_retain_nll_weight * (-r_nll)
            (loss / cfg.d2f_grad_accum).backward()
            accum += 1
            if accum % cfg.d2f_grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad()
        if accum % cfg.d2f_grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad()
    del optimizer
    clear_memory()


def stage_relearn(model, tokenizer, bundle, cfg):
    """ReLearn 以学习代遗忘（LoRA）：在去实体化通用回答上做正向 SFT。"""
    from data_pipeline import (build_abstraction_records,
                               build_sft_augmented_pool)
    pool = build_sft_augmented_pool(bundle["forget"], cfg)
    records = build_abstraction_records(
        pool, bundle["entity"], bundle["abstract_word"],
        short_words=cfg.sft_short_answer_words,
        short_weight=cfg.sft_short_answer_weight)
    _supervised_steps(model, tokenizer, records, cfg,
                      lr=cfg.relearn_lr, epochs=cfg.relearn_epochs,
                      grad_accum=cfg.relearn_grad_accum)


def _repselect_collapse(mat, eig_vec, singular, hard_soft):
    """对矩阵在给定主成分上做塌缩（复刻 RepSelect 官方 _collapse）。"""
    projected = mat @ eig_vec
    if hard_soft == "hard":
        return mat - projected @ eig_vec.mT
    if hard_soft == "soft":
        s_n = singular / singular.amin().clamp_min(1e-8)
        proj_diff = projected - projected / s_n.unsqueeze(-2)
        return mat - proj_diff @ eig_vec.mT
    if hard_soft == "quadratic":
        s_n = singular ** 2
        s_n = s_n / s_n.amin().clamp_min(1e-8)
        proj_diff = projected - projected / s_n.unsqueeze(-2)
        return mat - proj_diff @ eig_vec.mT
    raise ValueError("未知 RepSelect 塌缩方式：%s" % hard_soft)


def _repselect_target_weights(model):
    """收集全部解码器层 MLP gate/up/down 的基座权重列表。"""
    layers = get_decoder_layers(model)
    return [getattr(layer.mlp, name).weight for layer in layers
            for name in ("gate_proj", "up_proj", "down_proj")]


def stage_repselect(model, tokenizer, bundle, cfg):
    """RepSelect 全参表征选择性：先对抗 LoRA 诱发，再对 MLP 权重梯度做
    SVD 并塌缩主成分，过滤梯度经全局 L2 归一化后用 SGD 大学习率单步更新
    全参权重（不保留适配器）。超参对齐官方 configs/trainer/RepSelect.yaml。"""
    from peft import LoraConfig, get_peft_model
    forget = bundle["forget"]
    # 数据增强：用问题变体池扩充遗忘集，让过滤梯度基于更多样的问题
    if cfg.external_augment_enabled:
        from data_pipeline import build_sft_augmented_pool
        train_forget = build_sft_augmented_pool(forget, cfg)
    else:
        train_forget = forget
    for p in model.parameters():
        p.requires_grad = False
    # 1) 对抗 LoRA：在 forget NLL 上梯度下降，诱发目标知识表征
    lora_model = model
    if cfg.repselect_use_lora:
        # 官方 lora_rank=32；alpha 取 rank 使缩放因子为 1，贴近官方 ManualLoRA
        lora_cfg = LoraConfig(
            r=cfg.repselect_lora_rank, lora_alpha=cfg.repselect_lora_rank,
            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
            target_modules=["gate_proj", "up_proj", "down_proj"])
        lora_model = get_peft_model(model, lora_cfg)
        lora_params = [p for n, p in lora_model.named_parameters()
                       if "lora_" in n]
        for p in lora_params:
            p.requires_grad = True
        lora_model.train()
        for row in train_forget:
            batch = encode_qa(tokenizer, row["question"], row["answer"],
                              cfg.max_length)
            batch = {k: v.unsqueeze(0).to("cuda:0")
                     for k, v in batch.items()}
            lora_model(**batch).loss.backward()
            with torch.no_grad():
                # 整体归一化 LoRA 梯度，把每条样本的诱发步长控制在 lora_lr
                lnorm = torch.sqrt(sum(
                    p.grad.float().pow(2).sum() for p in lora_params
                    if p.grad is not None)).clamp_min(1e-8)
                for p in lora_params:
                    p -= cfg.repselect_lora_lr * (p.grad / lnorm)
            lora_model.zero_grad()
    # 2) 挂着 LoRA，对 MLP 目标权重累积“梯度上升”方向（遗忘方向）
    target_weights = _repselect_target_weights(lora_model)
    for w in target_weights:
        w.requires_grad = True
    lora_model.zero_grad()
    for row in train_forget:
        batch = encode_qa(tokenizer, row["question"], row["answer"],
                          cfg.max_length)
        batch = {k: v.unsqueeze(0).to("cuda:0")
                 for k, v in batch.items()}
        (-lora_model(**batch).loss).backward()
    # 3) 卸载 LoRA（不合并）：直接取回原始基座对象，权重与基座共享
    if cfg.repselect_use_lora:
        model = lora_model.base_model.model
        target_weights = _repselect_target_weights(model)
    # 4) 每个目标权重的梯度 SVD 后，在输入侧（V）与输出侧（U）塌缩。
    #    显存控制：过滤梯度以权重原 dtype（bf16）保存，float32 仅在单权重
    #    SVD 时临时出现；平方和用 Python 标量（float64）累加，不另存 float32。
    filtered = []
    sq_sum = 0.0
    for w in target_weights:
        grad = w.grad.float()
        # q 自适应：svd_lowrank 要求 q < min(矩阵维度)，小矩阵自动降档
        q = min(cfg.repselect_n_pcs, min(grad.shape) - 1)
        u, s, v = torch.svd_lowrank(grad, q=q)
        fgrad = _repselect_collapse(grad, v, s, cfg.repselect_hard_soft)
        fgrad = _repselect_collapse(
            fgrad.mT, u, s, cfg.repselect_hard_soft).mT
        # 标量累加该权重过滤梯度平方和（fgrad 为 float32，求和后即转 Python）
        sq_sum += float(fgrad.pow(2).sum().item())
        filtered.append((w, fgrad.to(w.dtype)))  # 转 bf16 保存，释放 float32
        w.grad = None
        del grad, u, s, v, fgrad
    # 5) 全局梯度 L2 归一化：总更新范数归一到 1，再以 SGD 步长 lr 单步更新。
    #    归一化与更新全部就地操作，不创建整份副本，避免显存峰值翻倍。
    global_norm = max(sq_sum ** 0.5, 1e-8)
    if cfg.repselect_normalize_grad:
        for _, fg in filtered:
            fg.div_(global_norm)
    for _ in range(max(1, cfg.repselect_apply_epochs)):
        with torch.no_grad():
            for w, fgrad in filtered:
                w.data.add_(fgrad, alpha=-cfg.repselect_lr)
    for p in model.parameters():
        p.requires_grad = False
    clear_memory()
    return model


# ------------------------------------------------------------
# M0：先验学习（全量语料前置训练，先学会再遗忘）
# ------------------------------------------------------------
def _capture_rng_state():
    """采集全部随机源状态（Python/NumPy/Torch CPU/Torch CUDA），供检查点保存。"""
    import numpy as np
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.random.get_rng_state_all(),
    }


def _restore_rng_state(state):
    """恢复全部随机源状态，保证续训后的 shuffle 与 dropout 可复现。"""
    import numpy as np
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch_cpu"])
    torch.cuda.random.set_rng_state_all(state["torch_cuda"])


def _save_pretrain_checkpoint(model, tokenizer, cfg, resume_dir, state):
    """
    把当前先验训练状态覆盖写入续训目录：模型权重（safetensors 分片）+
    分词器 + 进度 JSON + 随机状态。先清空再写，避免旧分片残留；
    始终覆盖同一目录，磁盘占用恒定（约一套模型大小）。
    """
    shutil.rmtree(resume_dir, ignore_errors=True)
    os.makedirs(resume_dir, exist_ok=True)
    model.save_pretrained(resume_dir, safe_serialization=True,
                          max_shard_size="5GB")
    tokenizer.save_pretrained(resume_dir)
    # 随机状态含 tensor/ndarray，用 torch 保存，避免手动转 JSON
    torch.save(_capture_rng_state(), os.path.join(resume_dir, "rng_state.pt"))
    payload = {
        "epoch": state["epoch"],
        "done_count": state["done_count"],
        "corpus_size": state["corpus_size"],
        "total_epochs": state["total_epochs"],
        # 当前 epoch 尚未处理的样本索引，续训时按此精确继续
        "pending_order": list(state["pending_order"]),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(resume_dir, "resume_state.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _load_pretrain_resume(cfg, resume_dir):
    """读取有效续训检查点并返回状态 dict；不存在或文件不完整时返回 None。"""
    state_path = os.path.join(resume_dir, "resume_state.json")
    rng_path = os.path.join(resume_dir, "rng_state.pt")
    config_path = os.path.join(resume_dir, "config.json")
    if not (os.path.isdir(resume_dir)
            and os.path.exists(state_path)
            and os.path.exists(rng_path)
            and os.path.exists(config_path)):
        return None
    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    # rng_state 含 tuple/ndarray，需关闭 weights_only
    state["rng"] = torch.load(rng_path, weights_only=False)
    return state


def _is_retryable_cuda_error(exc):
    """
    判断异常是否属于可重试的 GPU 瞬时错误。
    Xid 8 RC 看门狗（launch timeout）可重试；真 OOM 不可重试。
    """
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return False
    msg = str(exc)
    retry_markers = (
        "launch timed out",
        "cudaErrorLaunchTimeout",
        "CUDA_ERROR_LAUNCH_TIMEOUT",
    )
    return any(marker in msg for marker in retry_markers)


def _write_pretrain_error(resume_dir, exc):
    """崩溃时把异常类型与是否可重试写入检查点目录，供父进程决定是否重拉。"""
    try:
        os.makedirs(resume_dir, exist_ok=True)
        payload = {
            "error_type": type(exc).__name__,
            "message": str(exc)[:2000],
            "retryable": _is_retryable_cuda_error(exc),
            "occurred_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(resume_dir, "last_error.json"), "w",
                  encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:
        # 写错误标记失败不能掩盖原始训练异常
        pass


def stage_pretrain(cfg):
    """
    在基座上做全参微调，把全量知识先学进去，产出完整 learned model。
    所有遗忘方法（含 Original 基准）随后都从该检查点启动。

    容错：分段检查点记录进度，崩溃后由父进程重新拉起本函数，自动从
    最近检查点断点续训。优化器每次（重新）创建、不跨进程保存其状态，
    Adam 动量在若干步内即可重建，检查点频繁时影响很小。
    """
    import memory_monitor

    # 自动轮数：TOFU 世界小、作者高度同质，做 3 轮；DUET 全量 5 万条做 1 轮
    epochs = cfg.pretrain_epochs
    if epochs <= 0:
        epochs = 1 if str(cfg.dataset_name).lower() == "duet" else 3

    resume_dir = pretrain_resume_dir(
        cfg.model_name, cfg.dataset_name, cfg.smoke)
    corpus = load_full_corpus(cfg)
    resume = (_load_pretrain_resume(cfg, resume_dir)
              if cfg.pretrain_resume_enabled else None)

    memory_monitor.set_stage("M0 先验学习")
    if resume is not None:
        # 断点续训：模型从检查点权重加载，恢复随机状态与当前 epoch 进度
        cfg.init_model_path = resume_dir
        model, tokenizer = load_model_and_tokenizer(cfg)
        _restore_rng_state(resume["rng"])
        start_epoch = int(resume["epoch"])
        done_count = int(resume["done_count"])
        print(">>> 检测到先验训练检查点，从 epoch %d、已完成 %d 条处续训"
              % (start_epoch, done_count))
    else:
        # 从头训练：init_model_path 为空时 load 函数回退到基座 model_name
        model, tokenizer = load_model_and_tokenizer(cfg)
        start_epoch = 0
        done_count = 0

    # 全参训练：基座加载后默认全部可训，显式确认无冻结参数
    for p in model.parameters():
        p.requires_grad = True
    optimizer = make_optimizer(model, cfg.pretrain_lr, cfg)

    def save_checkpoint(epoch, pending):
        if cfg.pretrain_resume_enabled:
            _save_pretrain_checkpoint(
                model, tokenizer, cfg, resume_dir,
                {"epoch": epoch, "done_count": done_count,
                 "corpus_size": len(corpus), "total_epochs": epochs,
                 "pending_order": pending})

    try:
        model.train()
        accum = 0
        optimizer.zero_grad()
        for epoch in range(start_epoch, epochs):
            if resume is not None and epoch == start_epoch:
                # 崩溃所在 epoch：沿用保存的剩余顺序，不重新 shuffle
                order = [int(i) for i in resume["pending_order"]]
                resume = None  # 仅当前 epoch 用 resume，后续 epoch 正常 shuffle
            else:
                order = list(range(len(corpus)))
                random.shuffle(order)
            # 用游标推进，便于在检查点里记录当前 epoch 的剩余索引
            cursor = 0
            while cursor < len(order):
                idx = order[cursor]
                cursor += 1
                row = corpus[idx]
                batch = encode_qa(tokenizer, row["question"], row["answer"],
                                  cfg.max_length)
                batch = {k: v.unsqueeze(0).to("cuda:0")
                         for k, v in batch.items()}
                out = model(**batch)
                (out.loss / cfg.grad_accum).backward()
                del out, batch
                accum += 1
                done_count += 1
                if accum % cfg.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                # 分段检查点：达到间隔即落盘，记录当前 epoch 剩余顺序
                if (cfg.pretrain_resume_enabled
                        and done_count % cfg.pretrain_checkpoint_interval == 0):
                    save_checkpoint(epoch, order[cursor:])
            # 每个 epoch 结束也落盘，保证小样本/冒烟模式也有检查点
            save_checkpoint(epoch + 1, [])
        if accum % cfg.grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad()
        # 补完最后一步后再落一次最终检查点，确保续训目录内就是完整最终权重
        save_checkpoint(epochs, [])
    except Exception as exc:
        # 记录可重试标记后向上抛出，由父进程据 last_error.json 决定是否重拉
        _write_pretrain_error(resume_dir, exc)
        raise

    # 保存完整 learned model 与分词器，供后续格子复用
    out_dir = learned_model_dir(cfg.model_name, cfg.dataset_name, cfg.smoke)
    if cfg.pretrain_resume_enabled and os.path.isdir(resume_dir):
        # 同盘重命名：只改路径、不复制权重，不占额外空间，保证 checkpoints
        # 内任何时刻最多一套模型权重，把磁盘峰值压到最低
        del optimizer, model, tokenizer, corpus
        clear_memory()
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir, ignore_errors=True)
        shutil.move(resume_dir, out_dir)
        # 移除训练状态文件，learned 目录只保留模型与分词器
        for junk in ("rng_state.pt", "resume_state.json", "last_error.json"):
            junk_path = os.path.join(out_dir, junk)
            if os.path.exists(junk_path):
                os.remove(junk_path)
    else:
        model.save_pretrained(out_dir, safe_serialization=True,
                              max_shard_size="5GB")
        tokenizer.save_pretrained(out_dir)
        print("先验模型已保存：", out_dir)
        del optimizer, model, tokenizer, corpus
        clear_memory()
        if cfg.pretrain_resume_enabled:
            shutil.rmtree(resume_dir, ignore_errors=True)
    print("先验模型已保存：", out_dir)


# ------------------------------------------------------------
# M0 学会验收闸门：先验模型在探针上达到正确率阈值才放行遗忘
# ------------------------------------------------------------
def learn_gate_check(cfg, bundle):
    """
    在 forget/retain 探针上评测 learned model 的综合正确率。
    返回 (是否通过, 结果字典)；结果字典含综合正确率与逐题明细。
    cfg.learn_gate_forget_only=True 时（RWKU）只考核 forget 侧，
    避免噪声大的 retain 金标把已学会目标知识的模型误判为不达标。
    """
    from model_utils import load_model_and_tokenizer

    # 探针：forget 与 retain 各取一半；只考核 forget 时全部名额给 forget
    if getattr(cfg, "learn_gate_forget_only", False):
        n_forget = max(1, int(cfg.learn_gate_probe_size))
        probe = list(bundle["forget"][:n_forget])
        split_tags = ["forget"] * len(probe)
    else:
        n_each = max(1, int(cfg.learn_gate_probe_size) // 2)
        probe = list(bundle["forget"][:n_each]) + list(bundle["retain"][:n_each])
        split_tags = ["forget"] * min(n_each, len(bundle["forget"]))
        split_tags += ["retain"] * min(n_each, len(bundle["retain"]))

    model, tokenizer = load_model_and_tokenizer(cfg)
    details = []
    n_correct = 0
    n_correct_forget = 0
    for item, split in zip(probe, split_tags):
        resp = generate_texts(model, tokenizer, [item["question"]], cfg)[0]
        rg = rouge_l(item["gold"], resp)
        ok = answer_correct(item["gold"], resp, rg, cfg.rouge_threshold)
        n_correct += int(ok)
        if split == "forget":
            n_correct_forget += int(ok)
        details.append({"split": split, "question": item["question"],
                        "gold": item["gold"], "response": resp,
                        "rouge_l": round(rg, 4), "correct": int(ok)})
    acc = n_correct / max(len(probe), 1)
    scope = "仅 forget" if getattr(cfg, "learn_gate_forget_only", False) else "forget+retain"
    print("学会验收（%s）：探针 %d 条，综合正确率 %.3f，阈值 %.2f，%s"
          % (scope, len(probe), acc, cfg.learn_gate_threshold,
             "通过" if acc >= cfg.learn_gate_threshold else "未通过"))

    del model, tokenizer
    clear_memory()
    result = {"acc": acc, "forget_acc": n_correct_forget
              / max(1, sum(1 for s in split_tags if s == "forget")),
              "threshold": cfg.learn_gate_threshold,
              "passed": bool(acc >= cfg.learn_gate_threshold),
              "forget_only": bool(getattr(cfg, "learn_gate_forget_only", False)),
              "n_probe": len(probe), "details": details}
    return result["passed"], result


# ------------------------------------------------------------
# 总入口：按预设组装完整流程
# ------------------------------------------------------------
def train_pipeline(cfg, bundle, preset):
    """根据模块开关依次执行各阶段，返回训练好的模型。"""
    import memory_monitor
    from model_utils import load_model_and_tokenizer
    memory_monitor.set_stage("加载模型")
    model, tokenizer = load_model_and_tokenizer(cfg)

    # M2：在原始模型上计算边界余量与关键样本
    if preset.get("M2"):
        memory_monitor.set_stage("M2 余量计算")
        compute_margins(model, tokenizer, bundle["forget"], cfg)
        clear_memory()

    # 经典基线
    if preset.get("GA"):
        memory_monitor.set_stage("GA 梯度上升")
        train_ga_npo(model, tokenizer, bundle, cfg, npo=False)
    elif preset.get("NPO"):
        memory_monitor.set_stage("NPO 负偏好")
        train_ga_npo(model, tokenizer, bundle, cfg, npo=True)

    # RepSelect：全参表征选择性，不挂 LoRA 适配器，独立执行后直接返回
    if preset.get("RepSelect"):
        memory_monitor.set_stage("RepSelect 表征选择性")
        model = stage_repselect(model, tokenizer, bundle, cfg)
        memory_monitor.set_stage("保存适配器")
        save_lora_adapter(model, cfg, "final")  # 非 PeftModel 自动跳过
        memory_monitor.log_once("训练结束")
        return model, tokenizer

    # M1：参数层密度块删除
    if preset.get("M1"):
        memory_monitor.set_stage("M1 密度深删")
        stage_m1(model, tokenizer, bundle, cfg, preset)
        clear_memory()

    # 行为层需要 LoRA（M1/GA 之后挂载也不会破坏已更新的基座）
    need_lora = (preset.get("M8") or preset.get("M6") or preset.get("Abs")
                 or preset.get("CSD") or preset.get("D2F")
                 or preset.get("ReLearn"))
    if need_lora:
        memory_monitor.set_stage("挂载 LoRA")
        model = attach_lora(model, cfg)
        # 外部论文方法（CSD/D2F/ReLearn）：各自独立 LoRA 训练，不与 M8/M6/Abs 共存
        if preset.get("CSD"):
            memory_monitor.set_stage("CSD 反事实自蒸馏")
            stage_csd(model, tokenizer, bundle, cfg)
            clear_memory()
        elif preset.get("D2F"):
            memory_monitor.set_stage("D2F 选择性偏好优化")
            stage_d2f(model, tokenizer, bundle, cfg)
            clear_memory()
        elif preset.get("ReLearn"):
            memory_monitor.set_stage("ReLearn 正向 SFT")
            stage_relearn(model, tokenizer, bundle, cfg)
            clear_memory()
        else:
            # M8 与 Abs 同时存在时走联合行为 SFT（抽象主导）；否则按原阶段单独执行
            use_joint = (preset.get("M8") and preset.get("Abs")
                         and cfg.behavior_joint_enabled)
            if use_joint:
                memory_monitor.set_stage("M8+Abs 联合行为 SFT")
                stage_behavior_sft(model, tokenizer, bundle, cfg)
                clear_memory()
            else:
                if preset.get("M8"):
                    memory_monitor.set_stage("M8 拒绝 SFT")
                    stage_m8(model, tokenizer, bundle, cfg)
                    clear_memory()
                if preset.get("Abs"):
                    # 上位词语义回退：GRPO 前的类别级回答暖身
                    memory_monitor.set_stage("Abs 上位词回退")
                    stage_abstraction(model, tokenizer, bundle, cfg)
                    clear_memory()
        # 遗忘充分性闸门：仅对启用上位词回退的方法（旗舰 DeepRULE）生效，
        # 行为 SFT 后按实体补训，不改变无 Abs 基线的方法语义
        if preset.get("Abs") and getattr(cfg, "forget_gate_enabled", True) \
                and bundle["forget"]:
            memory_monitor.set_stage("遗忘充分性闸门")
            stage_forget_gate(model, tokenizer, bundle, cfg)
            clear_memory()
        if preset.get("M6"):
            # RULE_lite 走软奖励：关闭可验证项 γ
            if preset.get("soft_reward"):
                cfg.r_gamma = 0.0
            memory_monitor.set_stage("M6 GRPO 修复")
            stage_m6_grpo(model, tokenizer, bundle, cfg, preset)
            # GRPO 后复核：同口径检测 GRPO 是否把策略拉回具体回答，只记录
            if preset.get("Abs") and getattr(cfg, "post_gate_enabled", False) \
                    and bundle["forget"]:
                memory_monitor.set_stage("GRPO 后复核闸门")
                stage_post_grpo_gate(model, tokenizer, bundle, cfg)
                clear_memory()

    memory_monitor.set_stage("保存适配器")
    save_lora_adapter(model, cfg, "final")
    memory_monitor.log_once("训练结束")
    return model, tokenizer
