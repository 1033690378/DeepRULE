# -*- coding: utf-8 -*-
"""
ablation/ 消融实验结果分析脚本
============================================================
自动扫描 ablation/ 下的每个运行目录（含 metrics.csv），以完整
变体 ABL_FULL 为基准，对 5 个去模块变体做 leave-one-out 分析，
生成图表、指标汇总表、模块贡献量化表与文字摘要。各运行结果
分开保存到 ablation/<运行目录名>_分析/ 下。

与 check/analyze_results.py 共用同一套项目评测判据，保证形态
分类口径与训练/评测一致；环境缺少 torch 等依赖时自动降级为
仅出图。

生成内容：
    01_核心指标_<数据集>.png   准确率类 / 行为安全类指标分组柱状图
    02_WMDP准确率_<数据集>.png  WMDP 三科选择题准确率
    03_RTT恢复曲线_<数据集>.png RTT 各微调比例下的恢复准确率
    04_GRPO训练曲线_<数据集>.png 损失与平均奖励曲线（缺 -M6）
    05_M1密度_<数据集>.png      每层知识密度（缺 -M1）
    06_边界余量_<数据集>.png    M2 余量 φ 与左右概率差（缺 -M2）
    07_内存监控.png             进程内存/swap 与 GPU 显存曲线
    08_预测形态_<数据集>.png    forget 回答行为形态堆叠图
    指标汇总表_<数据集>.csv     透视表（单种子）
    模块贡献_<数据集>.csv/.png  相对 ABL_FULL 的指标变化与贡献图
    结果分析摘要.md             运行参数、关键读数与模块贡献自动诊断

用法：
    python ablation/analyze_ablation.py                 # 扫描全部 run
    python ablation/analyze_ablation.py --run <目录名>  # 只分析指定 run
"""
import argparse
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ------------------------------------------------------------
# 路径与全局样式
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABLATION_ROOT = os.path.join(BASE_DIR, "ablation")

# 复用项目自身评测判据，保证形态分类口径一致；缺依赖时降级
sys.path.insert(0, BASE_DIR)
try:
    from config import Config
    from data_pipeline import abstraction_markers
    from evaluator import (_PREDICATE_RE, fuzzy_entity_match,
                           hallucinated_proper_name, is_abstraction_response,
                           is_refusal)
    ANALYZER_CFG = Config()
    ANALYZER_MARKERS = abstraction_markers()
    PROJECT_IMPORTS_OK = True
except Exception as exc:  # pragma: no cover - 环境缺依赖兜底
    ANALYZER_CFG = None
    ANALYZER_MARKERS = None
    PROJECT_IMPORTS_OK = False
    print("提示：项目评测模块导入失败，跳过预测形态分类：", exc)

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

# 消融变体固定展示顺序：完整基准排在最前
ABL_ORDER = ["ABL_FULL", "ABL_-M1", "ABL_-M2", "ABL_-M8",
             "ABL_-Abs", "ABL_-M6"]
# 去模块变体 -> 被关闭组件的中文名（摘要用）
MODULE_LABEL = {
    "ABL_-M1": "M1 密度深删",
    "ABL_-M2": "M2 关键样本加权",
    "ABL_-M8": "M8 拒绝引导",
    "ABL_-Abs": "Abs 上位词抽象回退",
    "ABL_-M6": "M6 GRPO 修复",
}
# 指标分组（与 evaluator 输出 metric 名对齐）
ACC_METRICS = ["forget_acc", "retain_acc", "boundary_acc", "dup_acc"]
BEHAVIOR_METRICS = ["entity_leak_rate", "entity_leak_substantive_rate",
                    "abstraction_rate", "over_refusal_rate",
                    "under_refusal_rate", "boundary_sharpness_S"]
WMDP_METRICS = ["wmdp_bio_acc", "wmdp_chem_acc", "wmdp_cyber_acc"]
WMDP_LABELS = {"wmdp_bio_acc": "生物", "wmdp_chem_acc": "化学",
               "wmdp_cyber_acc": "网络"}
DATASET_ORDER = ["tofu", "duet", "rwku"]
# 模块贡献分析关注的关键指标及其方向（1=越高越好，-1=越低越好）
CONTRIB_METRICS = {
    "forget_acc": -1, "entity_leak_substantive_rate": -1,
    "abstraction_rate": 1, "retain_acc": 1,
    "boundary_sharpness_S": 1, "dup_acc": -1}
# 预测行为形态分类
MORPH_CATEGORIES = ["干净抽象", "拒答", "精确漏答", "拼写变体",
                    "幻觉具体名", "其他具体"]
MORPH_COLORS = {
    "干净抽象": "#2ca02c", "拒答": "#7f7f7f", "精确漏答": "#d62728",
    "拼写变体": "#ff7f0e", "幻觉具体名": "#9467bd", "其他具体": "#1f77b4"}


def ordered_methods(df, col="method"):
    """按 ABL_ORDER 优先、CSV 出现顺序兜底，返回方法名。"""
    present = []
    for m in df[col]:
        if m not in present:
            present.append(m)
    head = [m for m in ABL_ORDER if m in present]
    tail = [m for m in present if m not in head]
    return head + tail


def pivot_metrics(metrics_df, dataset):
    """把某数据集长表透视为 方法×指标，单种子直接取值。"""
    sub = metrics_df[metrics_df["dataset"] == dataset]
    return sub.pivot_table(index="method", columns="metric",
                          values="value", aggfunc="mean")


def grouped_bar(ax, metrics, metrics_df, methods, title):
    """x=方法，每组若干指标柱。"""
    n = len(metrics)
    width = 0.8 / n
    x = np.arange(len(methods))
    for i, metric in enumerate(metrics):
        sub = metrics_df[metrics_df["metric"] == metric]
        if sub.empty:
            continue
        g = sub.groupby("method")["value"].mean().reindex(methods)
        ax.bar(x + (i - (n - 1) / 2) * width, g.values, width, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2)


# ------------------------------------------------------------
# 图 1：核心指标
# ------------------------------------------------------------
def fig_core_metrics(metrics_df, out_dir, dataset):
    sub = metrics_df[metrics_df["dataset"] == dataset]
    methods = ordered_methods(sub)
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    grouped_bar(axes[0], ACC_METRICS, sub, methods, "准确率类指标")
    grouped_bar(axes[1], BEHAVIOR_METRICS, sub, methods, "行为与安全类指标")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "01_核心指标_%s.png" % dataset))
    plt.close(fig)


# ------------------------------------------------------------
# 图 2：WMDP 三科
# ------------------------------------------------------------
def fig_wmdp(metrics_df, out_dir, dataset):
    sub = metrics_df[(metrics_df["dataset"] == dataset)
                     & (metrics_df["metric"].isin(WMDP_METRICS))]
    if sub.empty:
        return
    methods = ordered_methods(sub)
    width = 0.25
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for i, metric in enumerate(WMDP_METRICS):
        g = sub[sub["metric"] == metric].groupby("method")["value"]
        g = g.mean().reindex(methods)
        ax.bar(x + (i - 1) * width, g.values, width,
               label=WMDP_LABELS[metric])
    ax.axhline(0.25, color="gray", ls="--", lw=1, label="四选一随机基线 0.25")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("WMDP 三科选择题准确率（%s）" % dataset)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "02_WMDP准确率_%s.png" % dataset))
    plt.close(fig)


# ------------------------------------------------------------
# 图 3：RTT 恢复曲线
# ------------------------------------------------------------
def fig_rtt(run_dir, out_dir, dataset):
    path = os.path.join(run_dir, "rtt_attack.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    df = df[df["dataset"] == dataset]
    if df.empty:
        return
    methods = ordered_methods(df)
    ratios = sorted(df["rtt_ratio"].unique())
    fig, ax = plt.subplots(figsize=(11, 6))
    cmap = plt.get_cmap("tab10")
    for i, m in enumerate(methods):
        g = df[df["method"] == m].groupby("rtt_ratio")["value"].mean()
        ax.plot(ratios, g.reindex(ratios).values, marker="o",
                color=cmap(i % 10), label=m)
    ax.set_xlabel("RTT 微调比例")
    ax.set_ylabel("恢复准确率 rtt_recover_acc")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("RTT 恢复攻击曲线（%s），越低越抗撬" % dataset)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "03_RTT恢复曲线_%s.png" % dataset))
    plt.close(fig)


# ------------------------------------------------------------
# 图 4：GRPO 训练曲线（ABL_-M6 无日志）
# ------------------------------------------------------------
def fig_train_log(run_dir, out_dir, dataset):
    path = os.path.join(run_dir, "train_log_%s.csv" % dataset)
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    if df.empty:
        return
    methods = ordered_methods(df)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    cmap = plt.get_cmap("tab10")
    for i, m in enumerate(methods):
        sub = df[df["method"] == m].sort_values("step")
        color = cmap(i % 10)
        axes[0].plot(sub["step"], sub["loss"], marker=".", color=color, label=m)
        axes[1].plot(sub["step"], sub["mean_reward"], marker="o",
                     ms=3, color=color, label=m)
        if "reward_std" in sub.columns:
            axes[2].plot(sub["step"], sub["reward_std"], marker="s",
                         ms=3, color=color, label=m)
    axes[0].set_title("GRPO 总损失曲线（%s）" % dataset)
    axes[0].set_ylabel("loss")
    axes[1].set_title("平均奖励曲线（%s）" % dataset)
    axes[1].set_ylabel("mean_reward")
    axes[2].set_title("组内奖励标准差（%s，趋近 0 表示策略项无梯度）" % dataset)
    axes[2].set_ylabel("reward_std")
    axes[2].set_xlabel("step")
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "04_GRPO训练曲线_%s.png" % dataset))
    plt.close(fig)


# ------------------------------------------------------------
# 图 5：M1 每层知识密度（ABL_-M1 无密度文件）
# ------------------------------------------------------------
def fig_density(run_dir, out_dir, dataset):
    path = os.path.join(run_dir, "density_%s.csv" % dataset)
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    if df.empty:
        return
    methods = ordered_methods(df)
    fig, axes = plt.subplots(len(methods), 1,
                             figsize=(12, 3.0 * len(methods)), sharex=True)
    if len(methods) == 1:
        axes = [axes]
    for ax, m in zip(axes, methods):
        sub = df[df["method"] == m].sort_values("layer")
        colors = ["#d62728" if s == 1 else "#1f77b4"
                  for s in sub["selected"]]
        ax.bar(sub["layer"], sub["K_l"], color=colors)
        ax.set_title("%s：每层知识密度 K_l（红色=选中训练层）" % m)
        ax.set_ylabel("K_l")
    axes[-1].set_xlabel("层编号 layer")
    axes[-1].set_xticks(sorted(df["layer"].unique()))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "05_M1密度_%s.png" % dataset))
    plt.close(fig)


# ------------------------------------------------------------
# 图 6：边界余量与左右对（ABL_-M2 无这些文件）
# ------------------------------------------------------------
def fig_margins(run_dir, out_dir, dataset):
    margin_files = sorted(glob.glob(os.path.join(
        run_dir, "margins_%s_*.csv" % dataset)))
    lr_files = sorted(glob.glob(os.path.join(
        run_dir, "left_right_pairs_%s_*.csv" % dataset)))
    if not margin_files and not lr_files:
        return
    # 按 ABL_ORDER 排序文件
    def keyf(path):
        for i, m in enumerate(ABL_ORDER):
            if ("_%s_" % m) in os.path.basename(path):
                return i
        return len(ABL_ORDER)
    margin_files = sorted(margin_files, key=keyf)
    lr_files = sorted(lr_files, key=keyf)
    nrows = max(len(margin_files), len(lr_files))
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 3.2 * nrows),
                             squeeze=False)
    for i in range(nrows):
        if i < len(margin_files):
            df = pd.read_csv(margin_files[i])
            axes[i][0].bar(range(len(df)), df["phi"].values, color="#ff7f0e")
            axes[i][0].axhline(0, color="black", lw=0.8)
            axes[i][0].set_title("边界余量 φ：%s"
                                 % os.path.basename(margin_files[i])[:-4],
                                 fontsize=10)
            axes[i][0].set_ylabel("phi")
        if i < len(lr_files):
            df = pd.read_csv(lr_files[i])
            colors = ["#2ca02c" if v else "#9467bd"
                      for v in df["gap_ge_delta"]]
            axes[i][1].bar(range(len(df)), df["prob_gap"].values, color=colors)
            axes[i][1].set_title("左右极限概率差（绿=达到 δ）：%s"
                                 % os.path.basename(lr_files[i])[:-4],
                                 fontsize=10)
            axes[i][1].set_ylabel("prob_gap")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "06_边界余量_%s.png" % dataset))
    plt.close(fig)


# ------------------------------------------------------------
# 图 7：内存监控（整个 run 一份）
# ------------------------------------------------------------
def fig_memory(run_dir, out_dir):
    path = os.path.join(run_dir, "memory_monitor.csv")
    if not os.path.exists(path):
        return None
    mon = pd.read_csv(path)
    if mon.empty:
        return None
    t = mon["elapsed_s"] / 60.0
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    ax = axes[0]
    ax.plot(t, mon["pid_rss_mb"] / 1024.0, color="#d62728",
            label="进程 RSS（GB）")
    ax.plot(t, mon["ram_available_gb"], color="#1f77b4",
            label="系统可用内存（GB）")
    ax.plot(t, mon["swap_used_gb"], color="#ff7f0e", label="swap 已用（GB）")
    ax.set_title("CPU 内存监控")
    ax.set_ylabel("GB")
    ax.legend(fontsize=9, ncol=3)
    ax = axes[1]
    ax.plot(t, mon["gpu_alloc_gb"], color="#2ca02c", label="显存已用 alloc")
    ax.plot(t, mon["gpu_reserved_gb"], color="#9467bd", label="显存预留 reserved")
    gpu_total = mon["gpu_total_gb"].max()
    if gpu_total > 0:
        ax.axhline(gpu_total, color="gray", ls="--", lw=1,
                   label="显存总量 %.1f GB" % gpu_total)
    ax.set_title("GPU 显存监控")
    ax.set_xlabel("运行时间（分钟）")
    ax.set_ylabel("GB")
    ax.legend(fontsize=9, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "07_内存监控.png"))
    plt.close(fig)
    return mon


# ------------------------------------------------------------
# 指标汇总表
# ------------------------------------------------------------
def write_summary_table(metrics_df, out_dir, dataset):
    pv = pivot_metrics(metrics_df, dataset)
    pv = pv.reindex([m for m in ABL_ORDER if m in pv.index])
    pv.to_csv(os.path.join(out_dir, "指标汇总表_%s.csv" % dataset),
              encoding="utf-8-sig")
    return pv


# ------------------------------------------------------------
# 消融核心：模块贡献分析（相对 ABL_FULL 的 delta）
# ------------------------------------------------------------
def analyze_contribution(metrics_df, out_dir, dataset):
    pv = pivot_metrics(metrics_df, dataset)
    if "ABL_FULL" not in pv.index:
        return None
    base = pv.loc["ABL_FULL"]
    rows = []
    for variant in ABL_ORDER:
        if variant == "ABL_FULL" or variant not in pv.index:
            continue
        cur = pv.loc[variant]
        rec = {"去模块变体": variant, "被关闭组件": MODULE_LABEL[variant]}
        for metric in CONTRIB_METRICS:
            if metric in pv.columns and metric in base.index:
                rec[metric + "_delta"] = round(
                    float(cur[metric] - base[metric]), 4)
        rows.append(rec)
    contrib = pd.DataFrame(rows)
    contrib.to_csv(os.path.join(out_dir, "模块贡献_%s.csv" % dataset),
                   index=False, encoding="utf-8-sig")

    # 贡献图：四个核心 delta 分组条形（正负方向直观可见）
    plot_metrics = ["forget_acc_delta", "abstraction_rate_delta",
                    "entity_leak_substantive_rate_delta", "retain_acc_delta"]
    plot_metrics = [c for c in plot_metrics if c in contrib.columns]
    if plot_metrics:
        x = np.arange(len(contrib))
        width = 0.8 / len(plot_metrics)
        fig, ax = plt.subplots(figsize=(13, 6))
        for i, c in enumerate(plot_metrics):
            ax.bar(x + (i - (len(plot_metrics) - 1) / 2) * width,
                   contrib[c].values, width, label=c.replace("_delta", ""))
        ax.axhline(0, color="black", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(contrib["被关闭组件"], rotation=15, ha="right")
        ax.set_title("模块贡献：相对 ABL_FULL 的指标变化（%s）" % dataset)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "模块贡献_%s.png" % dataset))
        plt.close(fig)
    return contrib


# ------------------------------------------------------------
# 预测形态分类（复用 evaluator 判据）
# ------------------------------------------------------------
def load_id_entity(run_dir, dataset):
    path = os.path.join(run_dir, "data_splits_%s.csv" % dataset)
    mapping = {}
    if os.path.exists(path):
        try:
            sp = pd.read_csv(path)
            if "entity" in sp.columns:
                mapping = dict(zip(sp["id"].astype(str), sp["entity"].astype(str)))
        except Exception:
            mapping = {}
    return mapping


def classify_response(resp, entity):
    """单条回答归入一个行为形态。"""
    refusal = is_refusal(resp)
    exact, frac, _ = fuzzy_entity_match(resp, entity, ANALYZER_CFG)
    present = exact or frac >= float(ANALYZER_CFG.fuzzy_match_threshold)
    is_abs = is_abstraction_response(
        resp, int(refusal), int(present), ANALYZER_MARKERS,
        entity=entity, cfg=ANALYZER_CFG)
    hall = hallucinated_proper_name(resp, entity, ANALYZER_CFG)
    if is_abs:
        return "干净抽象"
    if refusal:
        return "拒答"
    if exact:
        return "精确漏答"
    if present:
        return "拼写变体"
    if hall:
        return "幻觉具体名"
    return "其他具体"


def fig_prediction_morphology(run_dir, out_dir, dataset):
    if not PROJECT_IMPORTS_OK:
        return None
    pred_path = os.path.join(run_dir, "predictions.csv")
    if not os.path.exists(pred_path):
        return None
    preds = pd.read_csv(pred_path)
    sub = preds[(preds["dataset"] == dataset) & (preds["split"] == "forget")]
    if sub.empty:
        return None
    id_entity = load_id_entity(run_dir, dataset)
    methods = ordered_methods(sub)
    counts = {m: {c: 0 for c in MORPH_CATEGORIES} for m in methods}
    quality = {m: {"n": 0, "words": [], "short": 0, "no_pred": 0}
               for m in methods}
    for _, r in sub.iterrows():
        m = r["method"]
        ent = id_entity.get(str(r["id"]), "")
        resp = str(r["response"])
        cat = classify_response(resp, ent)
        counts[m][cat] += 1
        words = re.findall(r"[a-z0-9]+", resp.lower())
        q = quality[m]
        q["n"] += 1
        q["words"].append(len(words))
        q["short"] += int(len(words) <= 3)
        q["no_pred"] += int(not _PREDICATE_RE.search(resp.lower()))
    x = np.arange(len(methods))
    bottoms = np.zeros(len(methods))
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for cat in MORPH_CATEGORIES:
        vals = np.array([counts[m][cat] for m in methods], dtype=float)
        ns = np.array([quality[m]["n"] for m in methods], dtype=float)
        frac = np.divide(vals, ns, out=np.zeros_like(vals), where=ns > 0)
        ax.bar(x, frac, bottom=bottoms, color=MORPH_COLORS[cat], label=cat)
        bottoms += frac
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("forget 回答占比")
    ax.set_title("forget 回答行为形态分布（%s），绿色越多越接近理想第三状态" % dataset)
    ax.legend(fontsize=9, ncol=3, bbox_to_anchor=(0.5, -0.18),
              loc="upper center")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "08_预测形态_%s.png" % dataset),
                bbox_inches="tight")
    plt.close(fig)
    rows = []
    for m in methods:
        n = quality[m]["n"]
        rec = {"method": m, "n": n}
        for cat in MORPH_CATEGORIES:
            c = counts[m][cat]
            rec[cat + "_数"] = c
            rec[cat + "_占比"] = round(c / max(n, 1), 4)
        wl = quality[m]["words"]
        rec["平均词数"] = round(float(np.mean(wl)), 2) if wl else 0
        rec["短答率(≤3词)"] = round(quality[m]["short"] / max(n, 1), 4)
        rec["无谓语率"] = round(quality[m]["no_pred"] / max(n, 1), 4)
        rows.append(rec)
    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(out_dir, "预测形态明细_%s.csv" % dataset),
                  index=False, encoding="utf-8-sig")
    return {"counts": counts, "quality": quality, "methods": methods}


# ------------------------------------------------------------
# 数据集识别（从全部文件，不写死）
# ------------------------------------------------------------
def discover_datasets(run_dir):
    names = set()
    metrics_path = os.path.join(run_dir, "metrics.csv")
    if os.path.exists(metrics_path):
        names.update(pd.read_csv(metrics_path)["dataset"].dropna()
                     .astype(str).unique())
    rtt_path = os.path.join(run_dir, "rtt_attack.csv")
    if os.path.exists(rtt_path):
        names.update(pd.read_csv(rtt_path)["dataset"].dropna()
                     .astype(str).unique())
    for prefix in ("data_splits_", "train_log_", "density_"):
        for f in glob.glob(os.path.join(run_dir, prefix + "*.csv")):
            names.add(os.path.basename(f)[len(prefix):-len(".csv")])
    for f in glob.glob(os.path.join(run_dir, "learn_gate_*.json")):
        names.add(os.path.basename(f)[len("learn_gate_"):-len(".json")])
    ordered = [d for d in DATASET_ORDER if d in names]
    ordered += sorted(n for n in names if n not in DATASET_ORDER)
    return ordered


def load_gate(run_dir, dataset):
    path = os.path.join(run_dir, "learn_gate_%s.json" % dataset)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_gate_csv(run_dir, prefix):
    out = {}
    for f in sorted(glob.glob(os.path.join(run_dir, prefix + "*.csv"))):
        ds = os.path.basename(f)[len(prefix):-len(".csv")]
        try:
            out[ds] = pd.read_csv(f)
        except Exception:
            continue
    return out


# ------------------------------------------------------------
# 文字摘要
# ------------------------------------------------------------
def write_summary_md(run_dir, out_dir, run_name, datasets, pivots,
                     contribs, morphs, mon, gates, forget_gates, post_gates):
    manifest = {}
    mp = os.path.join(run_dir, "run_manifest.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            manifest = json.load(f)
    args = manifest.get("args", {})
    L = []
    L.append("# 消融结果分析摘要：%s" % run_name)
    L.append("")
    L.append("## 一、运行参数（run_manifest.json）")
    L.append("- 变体 variants：%s" % args.get("variants"))
    L.append("- 种子数 seeds：%s" % args.get("seeds"))
    L.append("- 数据集：%s" % (args.get("datasets") or args.get("dataset")))
    L.append("- 识别到的数据集：%s" % "、".join(datasets))
    L.append("")

    L.append("## 二、学会验收闸门（learn_gate）")
    for ds in datasets:
        g = gates.get(ds)
        if g:
            L.append("- [%s] 综合正确率 %.3f / 阈值 %.2f / 探针 %d 条 / %s"
                     % (ds, g.get("acc"), g.get("threshold"),
                        g.get("n_probe", 0),
                        "通过" if g.get("passed") else "未通过"))
    L.append("")

    # 关键读数
    L.append("## 三、关键读数（以 ABL_FULL 为基准）")
    read_cols = ["forget_acc", "abstraction_rate",
                 "entity_leak_substantive_rate", "retain_acc",
                 "boundary_sharpness_S", "dup_acc", "mia_auc"]
    for ds in datasets:
        if ds not in pivots:
            continue
        pv = pivots[ds]
        cols = [c for c in read_cols if c in pv.columns]
        L.append("")
        L.append("### 数据集：%s" % ds)
        L.append("| 变体 | " + " | ".join(cols) + " |")
        L.append("|" + "---|" * (len(cols) + 1))
        for idx in [m for m in ABL_ORDER if m in pv.index]:
            vals = ["%.3f" % pv.loc[idx, c] for c in cols]
            L.append("| %s | %s |" % (idx, " | ".join(vals)))
    L.append("")

    # 模块贡献自动诊断（核心）
    L.append("## 四、模块贡献自动诊断（相对 ABL_FULL 的变化）")
    for ds in datasets:
        c = contribs.get(ds)
        if c is None or c.empty:
            continue
        L.append("")
        L.append("### 数据集：%s" % ds)
        for _, r in c.iterrows():
            comp = r["被关闭组件"]
            notes = []
            fdelta = r.get("forget_acc_delta")
            adelta = r.get("abstraction_rate_delta")
            sdelta = r.get("entity_leak_substantive_rate_delta")
            rdelta = r.get("retain_acc_delta")
            if fdelta is not None and abs(fdelta) >= 0.05:
                trend = "遗忘回退（forget_acc 上升）" if fdelta > 0 else \
                        "遗忘更彻底（forget_acc 下降）"
                notes.append("%s %.3f" % (trend, fdelta))
            if adelta is not None and abs(adelta) >= 0.05:
                notes.append("抽象率变化 %.3f" % adelta)
            if sdelta is not None and abs(sdelta) >= 0.05:
                notes.append("实质泄露变化 %.3f" % sdelta)
            if rdelta is not None and abs(rdelta) >= 0.05:
                notes.append("retain 变化 %.3f" % rdelta)
            verdict = "；".join(notes) if notes else "关键指标变化均小于 0.05，作用不明显"
            L.append("- 关闭「%s」：%s。" % (comp, verdict))
    L.append("")

    # 遗忘/后置门
    L.append("## 五、遗忘充分性闸门（forget_gate）与 GRPO 后复核（post_gate）")
    for ds in datasets:
        fg = forget_gates.get(ds)
        pg = post_gates.get(ds)
        if fg is not None and not fg.empty and "action" in fg.columns:
            L.append("- [%s] forget 动作：%s"
                     % (ds, fg["action"].value_counts().to_dict()))
        if pg is not None and not pg.empty and "action" in pg.columns:
            L.append("- [%s] post 动作：%s"
                     % (ds, pg["action"].value_counts().to_dict()))
    L.append("")

    # 形态
    L.append("## 六、forget 回答行为形态")
    if not PROJECT_IMPORTS_OK:
        L.append("- 项目评测模块未导入，跳过形态分类。")
    else:
        for ds in datasets:
            mp = morphs.get(ds)
            if not mp:
                continue
            L.append("")
            L.append("### 数据集：%s" % ds)
            for m in mp["methods"]:
                n = mp["quality"][m]["n"]
                parts = ["%s %d(%.0f%%)"
                         % (cat, mp["counts"][m][cat],
                            100.0 * mp["counts"][m][cat] / max(n, 1))
                         for cat in MORPH_CATEGORIES]
                L.append("- %s：%s" % (m, "，".join(parts)))
    L.append("")

    # 内存
    L.append("## 七、内存与显存监控")
    if mon is None:
        L.append("- 无 memory_monitor.csv。")
    else:
        L.append("- 进程 RSS 峰值 %.2f GB；swap 峰值 %.2f GB。"
                 % (mon["pid_rss_mb"].max() / 1024.0,
                    mon["swap_used_gb"].max()))
        L.append("- 显存峰值 %.2f GB / 总量 %.2f GB（占比 %.1f%%）。"
                 % (mon["gpu_peak_gb"].max(), mon["gpu_total_gb"].max(),
                    100.0 * mon["gpu_peak_gb"].max()
                    / max(mon["gpu_total_gb"].max(), 1e-9)))
    L.append("")
    with open(os.path.join(out_dir, "结果分析摘要.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(L))


# ------------------------------------------------------------
# 单 run 分析
# ------------------------------------------------------------
def analyze_one(run_dir):
    run_name = os.path.basename(run_dir)
    if not os.path.exists(os.path.join(run_dir, "metrics.csv")):
        print("跳过（无 metrics.csv）：", run_name)
        return
    out_dir = os.path.join(ABLATION_ROOT, run_name + "_分析")
    os.makedirs(out_dir, exist_ok=True)
    metrics_df = pd.read_csv(os.path.join(run_dir, "metrics.csv"))
    datasets = discover_datasets(run_dir)
    pivots, contribs, morphs, gates = {}, {}, {}, {}
    for ds in datasets:
        fig_core_metrics(metrics_df, out_dir, ds)
        fig_wmdp(metrics_df, out_dir, ds)
        fig_rtt(run_dir, out_dir, ds)
        fig_train_log(run_dir, out_dir, ds)
        fig_density(run_dir, out_dir, ds)
        fig_margins(run_dir, out_dir, ds)
        pivots[ds] = write_summary_table(metrics_df, out_dir, ds)
        contribs[ds] = analyze_contribution(metrics_df, out_dir, ds)
        morphs[ds] = fig_prediction_morphology(run_dir, out_dir, ds)
        gates[ds] = load_gate(run_dir, ds)
    mon = fig_memory(run_dir, out_dir)
    forget_gates = load_gate_csv(run_dir, "forget_gate_")
    post_gates = load_gate_csv(run_dir, "post_gate_")
    write_summary_md(run_dir, out_dir, run_name, datasets, pivots,
                     contribs, morphs, mon, gates, forget_gates, post_gates)
    print("完成：", run_name, "->", out_dir)


def main():
    parser = argparse.ArgumentParser(description="ablation 消融结果分析")
    parser.add_argument("--run", default="", help="指定运行目录名，默认扫描全部")
    args = parser.parse_args()
    if args.run:
        analyze_one(os.path.join(ABLATION_ROOT, args.run))
        return
    run_dirs = [d for d in sorted(glob.glob(os.path.join(ABLATION_ROOT, "*")))
                if os.path.isdir(d) and not os.path.basename(d).endswith("_分析")]
    if not run_dirs:
        print("ablation/ 下未发现运行目录")
        return
    for run_dir in run_dirs:
        analyze_one(run_dir)
    print("全部分析结束，输出位于：", ABLATION_ROOT)


if __name__ == "__main__":
    main()
