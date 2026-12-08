# 开题补实验：关闭 Hadamard 与 MR 深度预算

本次仅提供入口及命令，未在本地运行完整 ImageNet/CUDA 量化。
本地 CPU 的 11 项 LS 控制测试与 4 项新增消融测试通过。

## 同步文件

将以下文件同步到服务器同一个 FIMA-Q 目录，保持相对路径：

- test_quant.py
- scripts/run_lsvit_mr.py
- utils/lsvit_mr.py
- utils/lsvit_protocol.py
- tests/test_mr_ablations.py

其余文件、模型权重、数据和依赖沿用原服务器环境。
启动器优先发现 checkpoints/vit_raw/model.safetensors，再检查默认 bin；
两个阶段必须使用相同 FP 来源、参数与当前代码。

## 检查

```bash
cd ~/autodl-tmp/FIMA-Q-Reproduction/FIMA-Q
conda activate fimaq
python -m unittest discover -s tests -p 'test_mr_ablations.py' -v
python scripts/run_lsvit_mr.py --variant screen --rotation none --seed 3407 --dry-run
python scripts/run_lsvit_mr.py --variant screen --rotation fixed --budget depth --seed 3407 --dry-run
```

## 窗口一：LS＋ReLU MR，不启用任何逐头 Hadamard

```bash
cd ~/autodl-tmp/FIMA-Q-Reproduction/FIMA-Q
conda activate fimaq
python -u scripts/run_lsvit_mr.py --variant screen --rotation none --budget uniform --seed 3407 --gpu 0 --gpu-slots 2 --resume && \
python -u scripts/run_lsvit_mr.py --variant relu --rotation none --budget uniform --seed 3407 --gpu 0 --gpu-slots 2 --resume
```

screen 是拟合并保存无旋转 MR，relu 从同一浮点来源加载这些 MR 状态后独立完成
量化初始化、LS/QDrop/AdaRound 和验证。两个阶段均关闭 Hadamard。
MR 权重增加旋转来源校验，拒绝把有旋转 MR 加载到无旋转组。
MR 总更新 36000，正式重建仍为每块 20000 步。

## 窗口二：LS＋Hadamard＋ReLU MR，按深度分配 MR 预算

```bash
cd ~/autodl-tmp/FIMA-Q-Reproduction/FIMA-Q
conda activate fimaq
python -u scripts/run_lsvit_mr.py --variant screen --rotation fixed --budget depth --seed 3407 --gpu 0 --gpu-slots 2 --resume && \
python -u scripts/run_lsvit_mr.py --variant relu --rotation fixed --budget depth --seed 3407 --gpu 0 --gpu-slots 2 --resume
```

blocks.0–3 各2000步，blocks.4–7 各3000步，blocks.8–11 各4000步。
全部先执行1000步，再复用权重、Adam矩和采样状态完成剩余步数；试跑计入36000步。
分配不依赖残差排序，但保留与残差组相同的评分及续训过程以控制开销。
改变的只有 MR 配额，正式 LS 重建仍为每块20000步。

## 时间、结果与比较

每项根据历史相近负载预留约3–4小时，实际受GPU并发和读取影响。
两窗口可使用相同 --gpu-slots 2 共享一张 GPU；串行运行则两组统一改为1。
不要在同一张GPU上混用并发槽配置。并发不保证总耗时减半。

screen 完成标记为 [SCREEN COMPLETE]；完整量化完成为 [WINDOW COMPLETE] relu。
--resume 仅复用当前指纹下的完整结果，内部未完成训练不自动断点续训。
修改代码后运行标识会变化，历史记录不会被自动视为新协议完成。

结果：checkpoints/lsvit_controls/mr/seed3407_<budget>_<hash>/mr_screen.json
与 checkpoints/quant_result/<time>_lsvit_mr_relu_seed3407_<hash>/method_result.json。
以实际 method_result.json 的 after.top1、status 和 calibration_hashes 核验。

无旋转组回答 MR 与旋转是否互补；深度组与同配方均匀/残差/打乱分配比较。
历史均匀66.582、残差67.052、打乱66.724仅作参考，先核对数据、FP、依赖及命令。
新入口改变代码/运行指纹，不自动声称历史记录为严格配对。
如要严格同版本配对，可在当前代码下运行相同命令，把 --budget depth 换为 uniform、
residual、shuffled；这不是本次要求必须新增的任务。
