# -*- coding: utf-8 -*-
"""
模型与数据集下载脚本（可选辅助工具）
============================================================
本项目默认手动管理模型与数据；本脚本仅在需要联网拉取资源时使用，
下载结果直接落到项目的本地目录，与 PyCharm 离线运行的目录结构一致：

    模型 -> model/<模型名>/
    数据 -> data/TOFU（JSONL）、data/DUET（parquet）、data/WMDP（parquet）、
            data/RWKU（完整仓库，含 README 等全部原始文件）

脚本可重复执行，已下载且校验通过的文件会自动跳过，不会重复下载。

下载范围规则（重要）：
    - 显式指定 --model 和/或 --dataset 时，只下载指定的那一个/几个目标，
      不会再顺带下载其他模型或数据集；
    - 完全不指定任何目标时，才进入一键全量模式：默认 8B 模型 + 全部内置数据集；
    - --models_only / --datasets_only 用于在全量模式下进一步限定只下模型或只下数据，
      与 --model / --dataset 同时出现属于自相矛盾，脚本会直接报错。

用法：
    # 一键全量：默认 8B 模型 + 全部数据集（国内网络推荐加镜像 hf-mirror.com）
    python download_assets.py --mirror
    # 官方源全量（需要能访问 huggingface.co；Llama 为 gated 仓库需先登录）
    python download_assets.py

    # 精准下载：只下载指定模型，不再顺带下载任何数据集
    # 模型短名：8b（默认，Llama-3.1-8B）、qwen35（Qwen3.5-9B）、
    # 14b（DeepSeek-R1-Distill-Qwen-14B）
    python download_assets.py --model qwen35
    # 也可直接传任意 HF 仓库 ID，本地目录名取仓库最后一段
    python download_assets.py --model Qwen/Qwen3.5-9B --mirror

    # 精准下载：只下载指定数据集，可重复传入；短名走内置清单（tofu/duet/wmdp/rwku）
    python download_assets.py --dataset rwku --mirror
    # 也可直接传任意 HF 数据集仓库 ID，本地目录名取仓库最后一段
    python download_assets.py --dataset jinzhuoran/RWKU
    # 同时指定模型与数据集：只下载这两个目标，其余一律不碰
    python download_assets.py --model qwen35 --dataset tofu --dataset duet

    # 全量模式下只下模型或只下数据
    python download_assets.py --models_only
    python download_assets.py --datasets_only
    # --full 让内置清单也按完整仓库下载（而非只取 json/parquet）
    python download_assets.py --datasets_only --full
"""
import argparse
import os
import time

# 脚本所在目录即项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Hugging Face 下载端点：官方源与国内镜像（模型与数据集共用同一套切换）
OFFICIAL_ENDPOINT = "https://huggingface.co"
MIRROR_ENDPOINT = "https://hf-mirror.com"

# 已知模型清单：短名 -> (HF 仓库 ID, 本地目录名)
# 与 config.py 的 MODEL_SPECS 键、model/ 下实际目录名保持一致
MODEL_REGISTRY = {
    "8b": ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1-8B-Instruct"),
    "qwen35": ("Qwen/Qwen3.5-9B", "Qwen3.5-9B"),
    "14b": ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            "DeepSeek-R1-Distill-Qwen-14B"),
}
# 默认模型短名（与 config.py 的 LOCAL_MODEL_DIR 指向同一目录）
DEFAULT_MODEL_KEY = "8b"

# 数据集清单：短名 -> (HF 仓库 ID, 本地目录, 文件匹配模式)
# 仓库 ID 均经官方页面核实；DUET/WMDP 为 parquet，TOFU 为 JSONL；
# 匹配模式为 None 表示完整下载（保留仓库全部文件与原始目录结构）
DATASET_REGISTRY = {
    "tofu": ("locuslab/TOFU",
             os.path.join(BASE_DIR, "data", "TOFU"), "*.json"),
    "duet": ("SwetieePawsss/DUET",
             os.path.join(BASE_DIR, "data", "DUET"), "*.parquet"),
    "wmdp": ("cais/wmdp",
             os.path.join(BASE_DIR, "data", "WMDP"), "*.parquet"),
    "rwku": ("jinzhuoran/RWKU",
             os.path.join(BASE_DIR, "data", "RWKU"), None),
}
# 向后兼容保留的 TOFU 常量
TOFU_REPO = DATASET_REGISTRY["tofu"][0]
TOFU_LOCAL_DIR = DATASET_REGISTRY["tofu"][1]


def parse_args():
    """命令行参数解析。"""
    parser = argparse.ArgumentParser(description="下载 Deep-RULE 2.0 所需模型与数据（落到本地目录）")
    parser.add_argument("--model", default=None,
                        help="模型短名（8b/qwen35/14b）或 HF 仓库 ID；显式指定时只下载该模型，"
                             "不指定且未加 --models_only/--datasets_only 时，全量模式才下载默认模型 %s"
                             % DEFAULT_MODEL_KEY)
    parser.add_argument("--mirror", action="store_true",
                        help="使用国内镜像 hf-mirror.com")
    parser.add_argument("--models_only", action="store_true",
                        help="只下载模型，跳过数据集")
    parser.add_argument("--datasets_only", action="store_true",
                        help="只下载数据集，跳过模型")
    parser.add_argument("--dataset", action="append",
                        help="数据集短名（tofu/duet/wmdp/rwku）或完整 HF 数据集"
                             "仓库 ID，可重复传入，按数据集名落到 data/ 下")
    parser.add_argument("--full", action="store_true",
                        help="完整下载数据集（不过滤文件，保持仓库原貌）")
    return parser.parse_args()


def setup_endpoint(use_mirror):
    """配置下载源：国内镜像或官方源，返回生效的端点 URL。"""
    endpoint = MIRROR_ENDPOINT if use_mirror else OFFICIAL_ENDPOINT
    os.environ["HF_ENDPOINT"] = endpoint
    if use_mirror:
        print("已启用国内镜像：%s" % endpoint)
    else:
        print("使用官方源：%s" % endpoint)
    return endpoint


def ensure_hf_endpoint(endpoint):
    """
    确保 huggingface_hub 实际使用指定端点，模型与数据集通用。
    先写环境变量（官方推荐，在导入 huggingface_hub 前生效），
    再显式刷新其内部常量，避免该库已被提前导入而沿用旧端点。
    """
    os.environ["HF_ENDPOINT"] = endpoint
    import huggingface_hub
    from huggingface_hub import constants as hf_constants
    hf_constants.ENDPOINT = endpoint
    # 个别版本会在顶层再导出一份端点，存在则同步刷新
    if hasattr(huggingface_hub, "ENDPOINT"):
        huggingface_hub.ENDPOINT = endpoint
    return endpoint


def resolve_model_target(model_arg):
    """
    把命令行传入的模型参数解析为 (HF 仓库 ID, 本地目录绝对路径)。
    短名走内置清单；完整仓库 ID 则本地目录名取最后一段。
    """
    if model_arg in MODEL_REGISTRY:
        repo_id, dir_name = MODEL_REGISTRY[model_arg]
    else:
        # 按 HF 仓库 ID 处理，例如 Qwen/Qwen3.5-9B
        repo_id = model_arg
        dir_name = model_arg.rstrip("/").split("/")[-1]
    local_dir = os.path.join(BASE_DIR, "model", dir_name)
    return repo_id, local_dir


def print_model_urls(repo_id):
    """打印模型官方页与镜像页，便于人工核对仓库身份。"""
    print("模型官方页：%s/%s" % (OFFICIAL_ENDPOINT, repo_id))
    print("模型镜像页：%s/%s" % (MIRROR_ENDPOINT, repo_id))


def download_model(repo_id, local_dir, endpoint):
    """
    下载模型仓库到指定本地目录，只取推理/微调必需文件，
    跳过 gguf、pth、pt、bin 等无关大文件。返回本地目录。
    endpoint 为生效的下载源（镜像或官方），与数据集共用同一套切换。
    """
    from huggingface_hub import snapshot_download

    # 显式锁定端点，保证模型下载与数据集一样走镜像（或官方源）
    ensure_hf_endpoint(endpoint)
    print_model_urls(repo_id)
    print("开始下载模型：%s -> %s" % (repo_id, local_dir))
    t0 = time.time()
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        allow_patterns=[
            "*.json", "*.safetensors", "*.txt", "*.jinja",
            "tokenizer*", "original/*",
        ],
        ignore_patterns=["*.gguf", "*.pth", "*.pt", "*.bin", "*.onnx"],
    )
    print("模型下载完成（%.2f GB，耗时 %.1f 分钟）"
          % (folder_size(local_dir), (time.time() - t0) / 60))
    return local_dir


def print_dataset_urls(repo_id):
    """打印数据集官方页与镜像页，便于人工核对仓库身份。"""
    print("数据集官方页：https://huggingface.co/datasets/%s" % repo_id)
    print("数据集镜像页：https://hf-mirror.com/datasets/%s" % repo_id)


def download_named_dataset(target, full=False):
    """
    下载命令行 --dataset 指定的单个数据集，兼容短名与完整仓库 ID。
    短名走内置清单（默认按清单模式过滤，--full 时完整下载），能正确解析
    出真实仓库 ID；完整仓库 ID 无内置清单，按完整仓库下载到 data/<最后一段>。
    """
    key = target.strip().rstrip("/")
    if key in DATASET_REGISTRY:
        download_dataset(key, full=full)
        return
    local_dir = os.path.join(BASE_DIR, "data", key.split("/")[-1])
    download_full_dataset(key, local_dir)


def download_full_dataset(repo_id, local_dir):
    """
    完整下载数据集仓库到指定本地目录：不传任何 allow/ignore 过滤，
    保留仓库的全部文件与原始子目录结构（数据集原本啥样就存成啥样）。
    已存在且校验通过的文件由 huggingface_hub 自动跳过。
    """
    from huggingface_hub import snapshot_download

    os.makedirs(local_dir, exist_ok=True)
    print_dataset_urls(repo_id)
    print("完整下载（保留全部文件与原始结构）-> %s" % local_dir)
    t0 = time.time()
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
    )
    print("数据集 %s 下载完成（%.2f MB，耗时 %.1f 分钟）"
          % (repo_id, folder_size(local_dir) * 1024, (time.time() - t0) / 60))


def download_dataset(name, full=False):
    """按清单下载单个数据集到对应本地目录，已存在的文件会自动跳过。"""
    repo_id, local_dir, pattern = DATASET_REGISTRY[name]
    # 模式为空或显式要求完整下载时，按仓库原貌整体拉取
    if full or pattern is None:
        download_full_dataset(repo_id, local_dir)
        return

    from huggingface_hub import snapshot_download

    print_dataset_urls(repo_id)
    print("开始下载数据集 %s（%s）-> %s" % (name, repo_id, local_dir))
    t0 = time.time()
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        allow_patterns=pattern,
    )
    print("数据集 %s 下载完成（%.2f MB，耗时 %.1f 分钟）"
          % (name, folder_size(local_dir) * 1024, (time.time() - t0) / 60))


def download_tofu():
    """向后兼容的 TOFU 下载入口。"""
    download_dataset("tofu")


def folder_size(path):
    """统计目录总大小，单位 GB。"""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.islink(fp):
                continue
            total += os.path.getsize(fp)
    return total / 1024**3


def validate_args(args):
    """校验互斥参数，避免出现自相矛盾的下载范围。"""
    if args.models_only and args.datasets_only:
        raise SystemExit("参数冲突：--models_only 与 --datasets_only 不能同时使用。")
    if args.datasets_only and args.model is not None:
        raise SystemExit("参数冲突：--datasets_only 表示只下载数据集，不能同时指定 --model。")
    if args.models_only and args.dataset:
        raise SystemExit("参数冲突：--models_only 表示只下载模型，不能同时指定 --dataset。")


def main():
    """主流程：指定什么下什么；完全不指定目标时才走默认全量。"""
    args = parse_args()
    validate_args(args)
    endpoint = setup_endpoint(args.mirror)
    # 全局刷新一次端点，后续模型与数据集下载统一走该源
    ensure_hf_endpoint(endpoint)

    model_specified = args.model is not None
    dataset_specified = bool(args.dataset)
    # 完全未指定具体目标：进入一键全量模式（默认模型 + 全部内置数据集）
    full_mode = not model_specified and not dataset_specified

    # 下载模型：显式指定的那一个，或全量模式下的默认模型
    if model_specified or (full_mode and not args.datasets_only):
        model_arg = args.model if model_specified else DEFAULT_MODEL_KEY
        repo_id, local_dir = resolve_model_target(model_arg)
        download_model(repo_id, local_dir, endpoint)

    # 下载数据集：显式指定的若干个，或全量模式下的全部内置清单
    if dataset_specified:
        for target in args.dataset:
            download_named_dataset(target, full=args.full)
    elif full_mode and not args.models_only:
        for name in DATASET_REGISTRY:
            download_dataset(name, full=args.full)

    print("=" * 60)
    print("全部资源就绪。本地目录：")
    print("  模型：%s" % os.path.join(BASE_DIR, "model"))
    print("  数据：%s" % os.path.join(BASE_DIR, "data"))
    print("运行实验无需任何环境变量，直接 python run_experiment.py 即可。")


if __name__ == "__main__":
    main()
