# spherical_self_convolution_analytical 迁移审查报告

## 1. 审查目标

本次审查的目的，是检查 `spherical_self_convolution_analytical` 是否从 OpenEvolve/physevolve 示例项目准确迁移到 AdaEvolve physics benchmark 中，是否遵循最小改动原则，以及是否保留核心 evaluator 指标、评分公式和 JSON 返回字段。

重点审查范围包括：

- 文件结构和核心文件是否完整迁移；
- `initial_program.py` 是否保持原始算法逻辑；
- `evaluator.py` 是否只做框架适配，未改变核心评估逻辑；
- `combined_score`、`accuracy_score`、`analytical_score` 等指标是否保持含义一致；
- 配置文件和运行入口是否正确指向 AdaEvolve 目标目录；
- 是否存在旧 OpenEvolve 路径、错误数据集引用或不必要行为变更。

## 2. 对比目录

源项目：

```text
/Users/issacguo/Desktop/physevolve/examples/spherical_self_convolution_analytical
```

目标项目：

```text
/Users/issacguo/Desktop/physics/AdaEvolve/benchmarks/physics/spherical_self_convolution_analytical
```

## 3. 文件结构对比

### 完全一致的核心文件

以下核心文件或数据集内容一致：

| 文件 | 结论 | 说明 |
|---|---|---|
| `initial_program.py` | 一致 | `diff` 无差异，初始算法未被改动。 |
| `dataset/figure1_120point_84plus_n20_n30_n40.json` | 一致 | `diff` 无差异，120 点主评估数据未被改动。 |
| `dataset/figure1_204point_method6.json` | 一致 | `diff` 无差异，Method 6 数据未被改动。 |
| `dataset/figure1_120point_84plus_n20_n30_n40.csv` | 一致 | SHA-256 一致。 |
| `dataset/figure1_120point_84plus_n20_n30_n40_report.md` | 一致 | SHA-256 一致。 |

### 有必要适配差异的文件

| 文件 | 变更类型 | 判断 |
|---|---|---|
| `evaluator.py` | `EvaluationResult` 导入从 `openevolve` 改为 `skydiscover`，并加入目标仓库 `sys.path` | 必要框架适配。核心评分逻辑未变。 |
| `config.yaml` | OpenEvolve 配置结构改为 AdaEvolve/skydiscover 配置结构 | 必要适配，但有若干搜索行为参数变化，见第 5 节。 |
| `run.sh` | OpenEvolve CLI 改为 `skydiscover-run` | 必要运行入口适配。 |
| `method6_gegenbauer.py` | 仅注释从 “OpenEvolve-style wrapper” 改为 “Framework wrapper used by AdaEvolve evaluators” | 低风险文案改动，不影响逻辑。 |
| `plot_checkpoint_scores.py` | 默认 checkpoint 目录改为查找 `outputs/*/checkpoints` 最新运行 | 可接受的输出目录适配，不影响 benchmark 评估。 |

### 源项目存在但目标项目缺失

| 文件 | 影响 | 风险 |
|---|---|---|
| `evaluation_metrics_report.md` | 评估指标说明文档未迁移 | 中低风险。不会影响运行，但削弱指标语义追踪和审计可读性。建议补回。 |
| `checkpoint_scores.png` | 历史绘图产物未迁移 | 低风险。非核心运行文件。 |
| `.DS_Store`、`__pycache__/*.pyc` | 源目录本地缓存/系统文件 | 不应作为迁移核心文件。目标目录也存在 `__pycache__`，建议清理但不影响逻辑。 |

### 目标项目新增内容

| 路径 | 影响 | 风险 |
|---|---|---|
| `outputs/adaevolve_100_20260428_221734/...` | 目标目录中已有运行输出 | 中低风险。不会改变 evaluator 逻辑，但 benchmark 源目录夹带运行产物，不利于复现实验和版本管理。 |
| `__pycache__/evaluator.cpython-312.pyc` | Python 缓存 | 低风险。建议从 benchmark 源目录清理。 |

## 4. 必要适配修改

以下修改属于合理的 AdaEvolve 迁移适配：

1. `evaluator.py:43-47`
   - 源项目使用 `from openevolve.evaluation_result import EvaluationResult`。
   - 目标项目改为：

   ```python
   REPO_ROOT = Path(__file__).resolve().parents[3]
   if str(REPO_ROOT) not in sys.path:
       sys.path.insert(0, str(REPO_ROOT))

   from skydiscover.evaluation.evaluation_result import EvaluationResult
   ```

   这是目标框架加载 evaluator 所必需的导入适配。除该导入块外，`evaluator.py` 与源项目没有核心逻辑差异。

2. `run.sh`
   - 源项目调用 `python -m openevolve.cli`。
   - 目标项目调用 `skydiscover-run initial_program.py evaluator.py --config config.yaml --search adaevolve --iterations 100 --output ...`。
   - 这是运行入口适配，路径指向正确。

3. `config.yaml`
   - 源项目使用 OpenEvolve 顶层 `database`、`llm.provider`、`primary_model` 等字段。
   - 目标项目使用 AdaEvolve/skydiscover 的 `llm.backend`、`llm.models`、`search.type`、`search.database` 等字段。
   - 配置可通过 `skydiscover.config.load_config(...)` 正常加载。

4. `plot_checkpoint_scores.py:11-24`
   - 新增 `find_latest_checkpoints_dir(...)`，用于适配 AdaEvolve 默认 `outputs/<run>/checkpoints` 目录。
   - 不参与 evaluator 评分，属于辅助脚本输出路径适配。

5. `method6_gegenbauer.py:168-170`
   - 仅 wrapper 文档字符串改动，无算法影响。

## 5. 可疑或不必要修改

### 5.1 `evaluation_metrics_report.md` 未迁移

- 源项目存在：`evaluation_metrics_report.md`
- 目标项目缺失。
- 该文件详细说明 `combined_score = 0.7 * accuracy_score + 0.3 * analytical_score`、Stage 1/Stage 2 行为、返回指标语义、测试数据集和超时设置。
- 这不是运行必需文件，但属于 benchmark 指标说明文件。缺失会降低迁移完整性和后续审计可读性。
- 风险等级：中低。
- 是否违反最小改动原则：不属于逻辑修改，但属于文件遗漏。

### 5.2 `config.yaml` 中搜索行为参数变化较多

目标配置在 `config.yaml:7-23`、`config.yaml:116-166` 进行了 OpenEvolve 到 AdaEvolve 的结构转换，这是必要的；但以下变化不完全是“一一迁移”：

- `max_iterations` 从源项目 `200` 改为目标项目 `100`。这符合此前“默认跑 100 轮”的要求，但相对于源项目属于行为变化。
- `llm.max_tokens` 从 `8192` 改为 `16384`，`llm.timeout` 从 `300` 改为 `600`。
- 源项目 `primary_model_weight=0.8`、`secondary_model_weight=0.2` 被折叠成单模型 `weight=1.0`。由于源项目两个模型名相同，实际影响较小，但仍属于搜索行为差异。
- 源项目 `database.feature_dimensions = ["accuracy_score", "analytical_score"]` 未以同名字段保留；目标改为 AdaEvolve 的 `fitness_weight`、`novelty_weight`、`diversity_strategy` 等搜索参数。
- 新增 `monitor`、`human_feedback_enabled`、动态岛、paradigm breakthrough 等 AdaEvolve 搜索功能。

这些变化不影响 evaluator 的核心评分公式或 JSON 指标，但会改变搜索过程和实验可比性。

风险等级：中。

建议：如果目标是严格复现实验，应单独记录这些搜索行为差异；如果目标只是迁移到 AdaEvolve 默认搜索，则可接受。

### 5.3 `run.sh` 删除了源脚本的 `-i/-r/-c/-v/-h` 手动参数解析

目标 `run.sh` 改用环境变量：

- `SKYDISCOVER_ITERATIONS`
- `SKYDISCOVER_OUTPUT_DIR`
- `SKYDISCOVER_MODEL`
- `SKYDISCOVER_API_BASE`
- `SKYDISCOVER_AGENTIC`

这是 AdaEvolve 风格运行入口，但相比源脚本减少了命令行恢复、清理和 verbose 参数。

风险等级：低到中。

是否影响核心 benchmark：不影响 evaluator、initial program 或数据集。

### 5.4 目标目录包含运行产物

目标目录存在：

```text
outputs/adaevolve_100_20260428_221734/
__pycache__/
```

这些不改变评估逻辑，但 benchmark 源目录中夹带运行产物会影响迁移清洁度和后续文件结构审查。

风险等级：低。

## 6. evaluator.py 核心逻辑对比

### 6.1 输入输出接口

源项目和目标项目均提供：

- `evaluate(program_path: str) -> EvaluationResult`
- `evaluate_stage1(program_path: str) -> EvaluationResult`
- `evaluate_stage2(program_path: str) -> EvaluationResult`
- 内部 `_evaluate_full(program_path: str) -> EvaluationResult`

目标项目的函数签名未改变。

唯一框架差异是 `EvaluationResult` 类型从 OpenEvolve 类切换为 AdaEvolve/skydiscover 类。两者均提供 `metrics` 和 `artifacts` 字段，因此属于必要适配。

### 6.2 combined_score 计算公式

源项目和目标项目一致：

```python
numerical_score = score_results["combined_score"]
weighted_combined_score = (
    NUMERICAL_SCORE_WEIGHT * numerical_score +
    ANALYTICAL_RIGOR_WEIGHT * rigor_score
)
```

其中：

- `NUMERICAL_SCORE_WEIGHT = 0.7`
- `ANALYTICAL_RIGOR_WEIGHT = 0.3`

目标项目未改变 `combined_score` 公式。

### 6.3 numerical_score / accuracy_score 计算方式

源项目和目标项目一致。

`calculate_score(...)` 内部使用对称相对误差：

```python
if abs(pred) + abs(ref) < 1e-12:
    error_i = 0.0
else:
    error_i = abs(pred - ref) / (abs(pred) + abs(ref))

score = 1.0 - mean_error
```

在 `_evaluate_full(...)` 中：

```python
numerical_score = score_results["combined_score"]
"accuracy_score": float(numerical_score)
```

注意：源项目最终返回字段名是 `accuracy_score`，不是 `numerical_score`。`numerical_score` 是内部变量名。

### 6.4 rigor_score / analytical_score 计算方式

源项目和目标项目一致。

目标项目仍调用：

```python
rigor_result = _run_analytical_rigor_evaluation(program_path)
rigor_score = rigor_result.get("rigor_score", 0.0)
"analytical_score": float(rigor_score)
```

没有发现解析度评分 prompt、解析 JSON、扣分逻辑或失败回退逻辑被改动。

### 6.5 测试样本、参考答案和误差计算

目标项目仍使用：

```python
EVALUATION_DATASET_PATH = DATASET_DIR / "figure1_120point_84plus_n20_n30_n40.json"
```

主数据集与源项目哈希一致，`load_test_dataset()`、`run_candidate_program()`、`calculate_score()` 没有 diff 差异。

未发现测试样本、参考值读取方式、误差公式、超时逻辑、失败样本惩罚逻辑被改动。

### 6.6 失败、异常和超时评分逻辑

目标项目与源项目一致：

- 程序读取失败：`combined_score=0.0, accuracy_score=0.0`
- 数据集读取失败：`combined_score=0.0, accuracy_score=0.0`
- Stage 2 异常：`combined_score=0.0, accuracy_score=0.0, analytical_score=0.0`
- Stage 1 判定非解析：`combined_score=0.0, accuracy_score=0.0`
- Stage 1 通过：临时 `combined_score=1.0, accuracy_score=1.0`，随后进入完整评估

未发现异常程序、超时程序评分逻辑被改变。

### 6.7 analytical 判断逻辑

目标项目与源项目一致。`ANALYTICAL_SOLUTION_JUDGEMENT_PROMPT`、`ANALYTICAL_RIGOR_PROMPT`、`_judge_analytical_solution(...)`、`_evaluate_analytical_rigor(...)`、解析 LLM JSON 的逻辑均未发生核心 diff。

## 7. JSON 返回指标对比

| 指标字段 | 源项目是否存在 | 目标项目是否存在 | 计算逻辑是否一致 | 是否高风险 | 说明 |
|---|---|---|---|---|---|
| `combined_score` | 是 | 是 | 是 | 否 | 完整评估中仍为 `0.7 * accuracy_score + 0.3 * analytical_score`。Stage 1 临时通过分也保持一致。 |
| `accuracy_score` | 是 | 是 | 是 | 否 | 来自 `calculate_score(...)` 的 `combined_score`，即 `1 - mean_symmetric_error`。 |
| `analytical_score` | 是 | 是 | 是 | 否 | 来自 LLM 解析度评估返回的 `rigor_score`。 |
| `numerical_score` | 否，作为内部变量存在 | 否，作为内部变量存在 | 是 | 否 | 最终 metrics 不返回该字段；其含义映射到 `accuracy_score`。 |
| `rigor_score` | 否，作为内部变量/rigor_result 字段存在 | 否，作为内部变量/rigor_result 字段存在 | 是 | 否 | 最终 metrics 不返回该字段；其含义映射到 `analytical_score`。 |
| `mean_symmetric_error` | 内部 `score_results` 存在，最终 metrics 不返回 | 内部 `score_results` 存在，最终 metrics 不返回 | 是 | 否 | 打印输出使用，未作为最终 `EvaluationResult.metrics` 字段。 |
| `success_rate` | 内部 `score_results` 存在，最终 metrics 不返回 | 内部 `score_results` 存在，最终 metrics 不返回 | 是 | 否 | 打印输出使用。 |
| `num_success` | 内部 `score_results` 存在，最终 metrics 不返回 | 内部 `score_results` 存在，最终 metrics 不返回 | 是 | 否 | 打印输出使用。 |
| `num_failed` | 内部 `score_results` 存在，最终 metrics 不返回 | 内部 `score_results` 存在，最终 metrics 不返回 | 是 | 否 | 打印输出使用。 |
| `num_total` | 内部 `score_results` 存在，最终 metrics 不返回 | 内部 `score_results` 存在，最终 metrics 不返回 | 是 | 否 | 打印输出使用。 |
| `artifacts.stage` | 是 | 是 | 是 | 否 | Stage 标记保留。 |
| `artifacts.failure_stage` | 是 | 是 | 是 | 否 | 失败阶段标记保留。 |
| `artifacts.analytical_judgement` | 是 | 是 | 是 | 否 | `evaluate(...)` 路径下合并 Stage 1 判断；AdaEvolve cascade 路径也会通过 stage artifacts 合并。 |
| `artifacts.stderr` | 仅部分失败路径存在 | 仅部分失败路径存在 | 是 | 否 | 目标 evaluator 未改动失败路径。 |
| `artifacts.traceback` | 仅部分失败路径存在 | 仅部分失败路径存在 | 是 | 否 | 目标 evaluator 未改动失败路径。 |
| `speed_score` | 否 | 否 | 不适用 | 否 | Analytical 项目没有速度评分；该指标属于 slope 项目。 |
| `scaling_score` | 否 | 否 | 不适用 | 否 | Analytical 项目没有扩展性评分；该指标属于 slope 项目。 |

结论：目标项目没有删除、重命名或改变源 evaluator 的核心 metrics 字段。唯一需要注意的是，源项目说明文档 `evaluation_metrics_report.md` 未迁移，导致字段语义说明缺失。

## 8. initial_program.py 对比

`initial_program.py` 在源项目和目标项目中完全一致：

- 函数签名未改变；
- `get_solution(n, alpha)` 入口未改变；
- 初始算法数学逻辑未改变；
- 数值计算方法未改变；
- 特殊点、边界条件处理未改变；
- 精度参数、截断参数、积分方式、递推方式未改变；
- 未发现为了提高分数而修改初始程序的迹象。

判断：符合最小改动原则。

## 9. 配置文件与运行入口检查

### 9.1 路径引用

目标 `run.sh` 正确指向：

```text
/Users/issacguo/Desktop/physics/AdaEvolve/benchmarks/physics/spherical_self_convolution_analytical/initial_program.py
/Users/issacguo/Desktop/physics/AdaEvolve/benchmarks/physics/spherical_self_convolution_analytical/evaluator.py
/Users/issacguo/Desktop/physics/AdaEvolve/benchmarks/physics/spherical_self_convolution_analytical/config.yaml
```

运行命令使用：

```bash
skydiscover-run initial_program.py evaluator.py --config config.yaml --search adaevolve --iterations 100 --output outputs/...
```

未发现错误引用旧 OpenEvolve 项目路径。

### 9.2 配置加载

目标配置已通过：

```python
skydiscover.config.load_config("benchmarks/physics/spherical_self_convolution_analytical/config.yaml")
```

加载结果确认：

- `max_iterations = 100`
- `checkpoint_interval = 10`
- `search.type = adaevolve`
- `population_size = 50`
- `num_islands = 6`
- `cascade_evaluation = True`
- `cascade_thresholds = [0.5, 0.5]`
- `max_solution_length = 60000`

### 9.3 OpenEvolve 残留

目标项目中未发现会导致运行依赖 OpenEvolve 的导入或 CLI 调用残留。

仅有数据集数值字符串中的普通文本匹配与历史运行产物，不构成路径引用错误。

### 9.4 运行入口行为差异

目标 `run.sh` 采用环境变量配置运行参数，而不是源脚本的 `getopts` 参数。该变化不影响 benchmark 核心逻辑，但会改变用户操作方式。

### 9.5 输出目录

目标默认输出：

```text
outputs/adaevolve_100_<timestamp>/
```

这是 AdaEvolve 运行入口合理行为。目标目录中已有一次运行输出，应视为运行产物而非迁移源文件。

## 10. 总体结论

结论：**迁移大体可用，但存在若干需要修复的风险点。**

理由：

1. 核心算法文件 `initial_program.py` 完全一致。
2. 核心数据集完全一致。
3. `evaluator.py` 除框架导入适配外没有核心逻辑 diff，`combined_score`、`accuracy_score`、`analytical_score` 计算方式保持一致。
4. 目标运行入口和配置能被 AdaEvolve/skydiscover 正确识别。
5. 存在文档遗漏、运行产物混入、配置搜索行为变化等非核心但影响审计完整性和实验可比性的风险点。

没有发现“随意修改核心评估逻辑”“改变 combined_score 公式”“删除核心返回指标”“修改测试数据集”“修改 initial_program 算法”的高风险问题。

## 11. 修复建议

以下建议均遵循最小改动原则，不涉及重写项目或修改核心评分公式。

### 建议 1：补回 `evaluation_metrics_report.md`

类型：文件遗漏修复。

是否属于必要迁移适配：否，但属于迁移完整性修复。

建议操作：

```bash
cp /Users/issacguo/Desktop/physevolve/examples/spherical_self_convolution_analytical/evaluation_metrics_report.md \
   /Users/issacguo/Desktop/physics/AdaEvolve/benchmarks/physics/spherical_self_convolution_analytical/evaluation_metrics_report.md
```

理由：该文件说明指标语义、权重和测试集，是 benchmark 审计的重要说明文件。

### 建议 2：清理运行产物和缓存

类型：目录卫生修复。

是否属于必要迁移适配：否。

建议从版本管理或交付包中排除：

```text
outputs/
__pycache__/
*.pyc
.DS_Store
checkpoint_scores.png
```

理由：这些文件不属于 benchmark 核心迁移内容，会干扰后续结构对比和复现实验。

### 建议 3：记录配置行为变化

类型：实验可比性说明。

是否属于必要迁移适配：部分是。

建议在目标项目说明中明确：

- 默认轮数从源项目 `200` 改为目标项目 `100`；
- LLM token/timeout 与模型权重配置从 OpenEvolve schema 改为 AdaEvolve schema；
- AdaEvolve 搜索功能新增动态岛、UCB、统一归档、paradigm breakthrough 等；
- evaluator 指标公式没有改变。

理由：这些变化影响搜索过程，不影响 evaluator 评分，但会影响与源项目运行结果的严格可比性。

### 建议 4：如需完全保持源脚本易用性，可恢复兼容参数

类型：运行入口易用性修复。

是否属于必要迁移适配：否。

建议：保留当前 `skydiscover-run` 调用，不改变核心命令，只可选增加 `-i/-h` 等薄包装参数。

理由：源 `run.sh` 支持 `-i/-r/-c/-v/-h`，目标改为环境变量后可用但交互习惯不同。该建议不影响 evaluator。

