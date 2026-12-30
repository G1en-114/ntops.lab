# REFERENCE

## 代码与技术文档
- NineToothed（九齿）编译器上游仓库与文档：https://github.com/InfiniTensor/ninetoothed
  - 基准 commit：`4295e9c767805b619418f9ab8d0692f186772b1b`
  - `CONTRIBUTING.md`、`scripts/check_contributing_style.py`
- `ntops.lab` 九齿算子集合与校验入口：https://github.com/InfiniTensor/ntops.lab
  - 基准 commit：`17b1dbd602fbbc84f35a5d37849becf6d8d72532`
  - 赛题统一发布的《赛题1-2-九齿（NineToothed）编译器优化评分标准说明》与《赛题1-2-算子测试清单》（`NTOPS-0001` ~ `NTOPS-1124`）
- Triton 语言与编译器文档：https://triton-lang.org
- 各目标硬件平台的运行时、编译器分支与官方文档：
  - **英伟达（NVIDIA）**：PyTorch CUDA、Triton 3.9
  - **沐曦（MetaX）**：MACA 3.10.2.6、PyTorch 2.10.0+metax、Triton 3.6.0（metax）
  - **昇腾（Ascend）**：CANN 9.0.0、`triton-ascend` 3.2.0、`torch_npu` 2.10.0（官方设备兼容层 `torch_npu.contrib.transfer_to_npu` 及官方社区对齐环境变量 `TORCH_NPU_USE_COMPATIBLE_IMPL=1` 文档：https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/ENV/docs/en/environment_variable_reference/TORCH_NPU_USE_COMPATIBLE_IMPL.md ）
  - **天数智芯（Iluvatar CoreX）**：CoreX 5.0.0、PyTorch 2.10.0+corex.5.0.0、Triton 3.2.0+corex.5.0.0
  - **摩尔线程（Moore Threads）**：MUSA 4.3.6、PyTorch 2.9.0、`torch_musa` 2.9.0、Triton 3.1.0+musa1.4.6（使用 `ntops_lab.device` 将硬编码的 `"cuda"` 设备请求路由至 `"musa"`）
  - **海光（Hygon）**：DTK / ROCm 运行时与 Triton 后端
- AscendC 编程接口官方文档（`GetBlockIdx`、`GetBlockNum`、`GetSubBlockIdx`、`KERNEL_TYPE_AIV_ONLY`、`DataCopyPad`）：CANN AscendC 官方开发指南，用于原生 AscendC 多核切分支持的设计与验证。
- TileLang-Ascend 可行性调研参考（仅用于技术调研评估，未进入提交代码）：
  - `tile-ai/tilelang-ascend`：https://github.com/tile-ai/tilelang-ascend
  - AscendNPU-IR “TileLang Integration” 文档：https://ascendnpu-ir.gitcode.com/en/developer_guide/conversion/tile_lang_interface.html

## 测试、评测与代码检查工具
- 正确性与性能测量：`pytest`、`triton.testing.do_bench`、PyTorch、CPython / `uv`。
- 代码规范与静态检查：`ruff`、NineToothed 上游 `scripts/check_contributing_style.py`、`ntops.lab` `tests/test_source_quality.py`。
- 多平台自动化验证与交错配对计时脚本（位于工作区复测归档，支持分片正确性校验、同随机种子交错配对计时、SHA-256 完整性校验及官方 `NTOPS-0001`~`NTOPS-1124` 计分汇总）。
- 测试算力环境：
  - 本地环境：NVIDIA GeForce RTX 5070 Laptop GPU；
  - 赛事/云端算力环境：沐曦 C550（及早期阶段 C500）、昇腾 Ascend 910B2、天数智芯 智铠 100（Iluvatar MR-V100）、摩尔线程 MTT S4000、海光 BW1000。

## AI 辅助工具声明
本项目研发、测试与文档整理过程中使用了以下 AI 辅助工具：
- **Claude**（Anthropic，通过 Claude Code）：参与编译器优化与平台适配实现、多平台测试脚本与流程构建、性能剖析与文档起草。
- **GPT**（OpenAI，通过 Codex）：参与逐提交代码审查、边界反例测试构造及部分后端修复实现（包括昇腾 Triton 兼容修复、索引化简、warp 策略与 AscendC 多核切分）。
- **Gemini**（Google）：参与阶段任务规划、官方赛题规范核对、跨平台实验安排、代码审查协调与评测报表整理。

所有代码改动、实验设计及测试结论均由参赛人本人审阅、决策并在本地及各目标硬件平台上实机验证确认。
