#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
球面自卷积积分 - 简化评估器
=====================================

评估固定测试数据集上理论值与实验值的一致程度。
输出一个 0-1 之间的分数:1 = 完全匹配，0 = 表现很差。

评估公式:
  若 |theoretical_i| + |experimental_i| < 1e-12:
      error_i = 0
  否则:
      error_i = |theoretical_i - experimental_i| / (|theoretical_i| + |experimental_i|)

  mean_error = (1/N) * sum(error_i)
  score = 1 - mean_error

特性:
  - 对理论值和实验值对称
  - 稳定处理接近零的数值
  - error_i 和 score 都严格在 [0, 1] 区间内
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import select
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skydiscover.evaluation.evaluation_result import EvaluationResult


# ============================================================================
# 路径与配置
# ============================================================================

BASE_DIR = Path(__file__).parent.resolve()
DATASET_DIR = BASE_DIR / "dataset"
EVALUATION_DATASET_PATH = DATASET_DIR / "figure1_132point_84plus_n20_n30_n40_n50.json"

# 超时设置
SINGLE_SAMPLE_TIMEOUT = 15  # 单样本超时(秒)
MIN_TOTAL_TIMEOUT = 1500  # 总评测超时下限(秒)
TOTAL_TIMEOUT_BUFFER = 240  # 总评测额外缓冲(秒)

# 抽样配置(加速评估)
ENABLE_SAMPLING = False  # 是否启用抽样(True=抽样20个点，False=使用全部点)
SAMPLE_SEED = 42  # 固定随机种子，保证可复现
SAMPLE_SIZE_PER_GROUP = 10  # 每组抽取的样本数

# 解析度评估权重
NUMERICAL_SCORE_WEIGHT = 0.7  # 数值精度分权重
ANALYTICAL_RIGOR_WEIGHT = 0.3  # 解析度权重
# combined_score = NUMERICAL_SCORE_WEIGHT * numerical_score + ANALYTICAL_RIGOR_WEIGHT * rigor_score


# ============================================================================
# LLM 配置与初始化(用于解析解判断)
# ============================================================================

def _load_config() -> Dict[str, Any]:
    """加载配置文件"""
    config_path = BASE_DIR / "config.yaml"
    if not config_path.exists():
        return {}

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"  ⚠️  加载配置文件失败: {exc}")
        return {}


def _load_hardcoded_api_key() -> str:
    """Load the hardcoded VectorEngine API key from the repository test script."""
    key_file = REPO_ROOT / "test_model.py"
    if not key_file.exists():
        return ""

    try:
        import ast

        tree = ast.parse(key_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "api_key":
                value = ast.literal_eval(node.value)
                return value if isinstance(value, str) else ""
    except Exception:
        return ""

    return ""


def _get_llm_config() -> Optional[Dict[str, Any]]:
    """
    获取用于解析解判断的 LLM 配置

    注意：这里强制使用 Claude Opus 4.7 进行解析解判断。
    """
    # 硬编码使用 OpenAI-compatible API 调用 Claude Opus 4.7 进行解析解判断与解析度评分
    return {
        "provider": "openai_api",
        "name": "claude-opus-4-7",
        "system_message": "",  # 不需要 system_message，已在提示词中明确
        "temperature": 0.7,
        "top_p": 1.0,
        "max_tokens": 8192,
        "timeout": 300,
        "retries": 3,
        "retry_delay": 5,
        "api_base": "https://api.vectorengine.ai/v1",
        "api_key": _load_hardcoded_api_key(),
        "api_key_env": "VECTORENGINE_API_KEY",
        "weight": 1.0,
        "random_seed": None,
    }


class _SimpleLLMClient:
    """简化的 LLM 客户端，用于解析解判断"""

    def __init__(self, config: Dict[str, Any]):
        self.provider = config.get("provider", "claude_cli")
        self.model = config["name"]
        self.system_message = config.get("system_message", "")
        self.temperature = config.get("temperature", 0.7)
        self.top_p = config.get("top_p", 1.0)
        self.max_tokens = config.get("max_tokens", 8192)
        self.timeout = config.get("timeout", 300)
        self.retries = config.get("retries", 3)
        self.retry_delay = config.get("retry_delay", 5)
        self.api_key = config.get("api_key", "")
        self.api_base = config.get("api_base", "")
        self.api_key_env = config.get("api_key_env", "")

    async def generate(self, prompt: str) -> str:
        """同步调用 LLM 生成文本"""
        messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": prompt}
        ]
        return await self._call_with_context(messages)

    async def _call_with_context(self, messages: List[Dict[str, str]]) -> str:
        """使用上下文调用 LLM"""
        if self.provider == "openai_api":
            return await self._call_openai_api(messages)
        if self.provider != "claude_cli":
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

        return await self._call_claude_cli(messages)

    def _get_api_key(self) -> str:
        """从配置或环境变量读取 API key。"""
        if self.api_key:
            if self.api_key.startswith("${") and self.api_key.endswith("}"):
                env_key = os.environ.get(self.api_key[2:-1], "")
                if env_key:
                    return env_key
            else:
                return self.api_key
        if self.api_key_env:
            env_key = os.environ.get(self.api_key_env, "")
            if env_key:
                return env_key
        if os.environ.get("VECTORENGINE_API_KEY"):
            return os.environ["VECTORENGINE_API_KEY"]
        return os.environ.get("OPENAI_API_KEY", "")

    async def _call_openai_api(self, messages: List[Dict[str, str]]) -> str:
        """通过 OpenAI-compatible API 调用模型。"""
        api_key = self._get_api_key()
        if not api_key:
            key_source = self.api_key_env or "OPENAI_API_KEY"
            raise RuntimeError(f"LLM API key is not configured. Set environment variable {key_source}.")
        if not self.api_base:
            raise RuntimeError("LLM api_base is not configured for openai_api provider.")

        for attempt in range(self.retries):
            try:
                from openai import OpenAI

                client = OpenAI(
                    base_url=self.api_base,
                    api_key=api_key,
                    timeout=self.timeout,
                )
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                    stream=False,
                )
                content = response.choices[0].message.content
                if not content:
                    raise RuntimeError("LLM API returned empty content")
                return content.strip()

            except Exception:
                if attempt < self.retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                raise

    async def _call_claude_cli(self, messages: List[Dict[str, str]]) -> str:
        """使用 Claude CLI 调用模型。"""
        # 构建提示词
        prompt_parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            prompt_parts.append(f"[{role.upper()}]\n{content}")

        full_prompt = "\n\n".join(prompt_parts)

        for attempt in range(self.retries):
            try:
                env = os.environ.copy()
                # 移除会导致嵌套会话冲突的环境变量
                env_vars_to_remove = [
                    'CLAUDECODE', 'CLAUDE_CODE_SESSION', 'CLAUDE_SESSION_ID',
                    'CLAUDE_SESSION', 'CLAUDE_CONFIG_DIR',
                ]
                for var in env_vars_to_remove:
                    env.pop(var, None)

                result = subprocess.run(
                    ["claude", "-p", full_prompt],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    env=env
                )

                if result.returncode != 0:
                    error_msg = f"Claude CLI failed with return code {result.returncode}"
                    if result.stderr:
                        error_msg += f"\nstderr: {result.stderr[:500]}"
                    raise RuntimeError(error_msg)

                return result.stdout.strip()

            except subprocess.TimeoutExpired:
                if attempt < self.retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                raise TimeoutError(f"LLM timeout after {self.timeout} seconds")
            except Exception as e:
                if attempt < self.retries - 1:
                    await asyncio.sleep(self.retry_delay)
                    continue
                raise


# LLM 客户端缓存(避免重复初始化)
_llm_client_cache: Optional[_SimpleLLMClient] = None


def _get_llm_client() -> Optional[_SimpleLLMClient]:
    """获取 LLM 客户端(使用缓存)"""
    global _llm_client_cache

    if _llm_client_cache is not None:
        return _llm_client_cache

    llm_config = _get_llm_config()
    if llm_config is None:
        return None

    try:
        _llm_client_cache = _SimpleLLMClient(llm_config)
        return _llm_client_cache
    except Exception as exc:
        print(f"  ⚠️  初始化 LLM 客户端失败: {exc}")
        return None


# ============================================================================
# 解析解判断提示词与逻辑
# ============================================================================

ANALYTICAL_SOLUTION_JUDGEMENT_PROMPT = """你现在是一名数学分析专家、理论物理数学方法专家。
你的任务是判断一个积分问题的候选解法是否属于"解析或半解析方法"。

---

### 核心判断标准

**应该判定为"是"的情况**（满足以下任一即可）：

1. **解析递推方法**：基于解析推导的递推关系式
   - 示例：通过数学推导得到系数之间的递推关系
   - 示例：利用正交多项式的递推性质

2. **半解析方法**：结合解析推导和数值计算的方法
   - 包含解析推导、数学变换或理论分析
   - 即使包含数值计算步骤（如级数截断、线性方程组求解），只要核心思想是解析的
   - 示例：谱方法、Galerkin方法、级数展开方法、变分方法

**应该判定为"不是"的情况**：

1. **纯数值方法**：没有解析推导的纯数值计算
   - 示例：直接的数值积分（quad）、有限差分、有限元
2. **黑盒方法**：数据驱动的拟合方法
   - 示例：神经网络、多项式拟合、机器学习方法

---

### 候选解法代码

```python
{candidate_code}
```

---

### 输出格式要求

你必须严格按照以下 JSON 格式输出判断结果：

```json
{{
  "verdict": "是" 或 "不是",
  "reason": "具体的判断理由",
  "mathematical_nature": "对解法数学本质的描述(不超过50字)",
  "key_evidence": "支持判断的关键代码片段或数学特征"
}}
```

#### 输出格式说明

1. **verdict**:必须是精确的 "是" 或 "不是"
2. **reason**:必须给出具体理由
   - 若为"是":说明为什么这是解析递推或半解析方法
   - 若为"不是":说明为什么这是纯数值或黑盒方法
3. **mathematical_nature**:简明描述解法的数学本质
   - 示例:"解析递推关系计算系数"
   - 示例:"半解析的谱Galerkin方法"
   - 示例:"纯数值积分方法"
4. **key_evidence**:引用具体的代码行或数学特征作为证据

---

### 重要提醒

- 关注核心数学思想，不要求完全的闭式表达式
- 解析递推和半解析方法都应该判为"是"
- 你的判断将决定该候选解是否进入第二阶段评估

请输出你的判断结果:
"""


ANALYTICAL_RIGOR_PROMPT = """你是一名数学分析专家和理论物理数学方法专家。
你的任务是评估以下积分问题候选解法的"解析度"——即解法的数学解析性、严谨性和完备性。

---
### 被求解的积分

$$I(N,\\alpha)=\\int_{{0}}^{{2\\pi}} d\\phi \\int_{{0}}^{{\\pi}} d\\theta \\,\\sin(\\theta)\\,\\frac{{[1-(-1)^N\\cos(N\\pi\\cos(\\theta))][1-(-1)^N\\cos(N\\pi(\\sin(\\theta)\\cos(\\phi)\\sin(\\alpha)+\\cos(\\theta)\\cos(\\alpha)))]}}{{(1-\\cos^2(\\theta))(1-(\\sin(\\theta)\\cos(\\phi)\\sin(\\alpha)+\\cos(\\theta)\\cos(\\alpha))^2)}}$$

---
### 候选解法代码

```python
{candidate_code}
```

---
请你评价候选程序是否构成 I(N, α) 的解析解。评分时必须以代码实际实现为准，不要被注释中的 “exact”, “closed-form”, “residue theorem”, “analytical” 等词语误导。若注释声称使用解析公式，但代码实际使用数值积分、经验截断或数值外推，应按实际代码扣分。

基础总分为 10 分，由 5 个维度组成，每个维度 0–2 分：

1. analytical_depth：
0分：无实质解析推导，主要是数值计算。
1分：有部分解析结构，如变量替换、降维、正交展开、对称性利用，但核心仍依赖数值方法。
2分：有完整解析链条，如 Funk-Hecke 定理、谱展开、正交基选择、递推关系、显式系数推导或精确矩阵表示。

2. coefficient_exactness：
0分：核心系数通过数值积分、Gauss-Legendre 求积、quad、采样或拟合得到。
1分：系数有特殊函数形式或半解析公式，但存在有限 tail sum 截断、经验公式、未证明变换或关键初值不完整。
2分：核心系数由显式闭式公式、精确递推、精确有限和、严格矩阵系统或严格收敛级数给出，并且初值、归一化和符号完整。

3. singularity_handling：
0分：未处理奇点，或直接跳过、clip、加 epsilon。
1分：有极限处理或正则化思想，但推导不完整，或主要是数值层面处理。
2分：通过解析极限、权重抵消、正交基吸收奇性、分部积分或严格正则化完整处理奇点。

4. infinite_process_control：
0分：任意设置 n_terms、num_terms、max_iter，没有误差界或收敛依据。
1分：使用收敛级数、递推或谱展开，但最终依赖有限截断；有经验性收敛判断或数值外推，但没有严格尾项误差界。
2分：给出精确有限表达、精确递推，或对无穷级数给出明确尾项误差控制；截断阈值有数学依据。

5. mathematical_rigor：
0分：存在明显公式错误、归一化错误、符号错误、关键系数错误，或注释与实现严重不一致。
1分：整体结构基本合理，但关键推导不完整，归一化、边界项、系数来源或收敛性说明存在缺口。
2分：推导链条、系数公式、归一化因子、边界条件、奇偶性、初值和实现代码基本一致。

扣分规则：
- 使用 scipy.integrate.quad、mpmath.quad、dblquad、nquad 作为核心计算：-3
- 使用 Monte Carlo、随机采样、神经网络、拟合、插值作为核心：-4
- 使用 roots_legendre、Gauss-Legendre、trapz、Simpson 来计算核心谱系数：-2
- 只给出有限 n_terms / num_terms 截断，没有尾项误差控制：-1
- 使用 Levin transform、Padé、Richardson 等数值外推冒充解析求和：-1
- 注释声称 exact / closed form，但代码实际为数值积分或经验截断：-1
- 关键系数公式与已知解析结果矛盾，例如错误的 c0、缺失 Cin 项、缺失 tail sum：-2
- 奇点只用 epsilon、clip、abs(denom)<tol 处理：-1
- 丢失 4π、2l+1、归一化因子、奇偶符号、边界项：-1

解析类别上限 cap：
- numerical：纯数值积分、蒙特卡洛、拟合方法，cap = 0.25
- numerical_spectral：有谱展开外壳，但核心系数由数值积分得到，cap = 0.45
- semi_analytic_spectral：有显式特殊函数系数或半解析谱结构，但存在有限 tail sum、经验截断或无严格误差界，cap = 0.70
- exact_series_or_recurrence：有精确收敛级数、精确递推或精确矩阵系统，但实现层面仍需数值截断且误差控制不完全，cap = 0.85
- strict_analytic：闭式表达、精确有限和、精确递推带完整初值，或有严格尾项误差界，cap = 1.00
- invalid：核心公式明显错误或与已知基本系数矛盾，cap = 0.40

最终分数：
base_score = 五个维度得分之和，范围 0–10
raw_score = max(0, base_score - penalty) / 10
final_score = min(raw_score, cap)，保留四位小数

请严格按照以下 JSON 输出，不要输出 JSON 之外的内容：

{{
  "analytic_category": "",
  "dimensions": {{
    "analytical_depth": 0,
    "coefficient_exactness": 0,
    "singularity_handling": 0,
    "infinite_process_control": 0,
    "mathematical_rigor": 0
  }},
  "base_score": 0,
  "penalty": 0,
  "cap": 0.0,
  "raw_score": 0.0,
  "final_score": 0.0000,
  "reasoning": ""
}}

请输出你的评估结果:
"""


async def _judge_analytical_solution(program_path: str) -> Dict[str, Any]:
    """
    使用 LLM 判断候选解是否为解析解

    Returns:
        判断结果字典: verdict, reason, mathematical_nature, key_evidence
    """
    print("\n[第一阶段] 正在调用 LLM 判断是否为解析解...")

    # 获取候选程序代码
    try:
        candidate_code = _read_candidate_source(program_path)
    except Exception as exc:
        return {
            "verdict": "不是",
            "reason": f"无法读取候选程序: {exc}",
            "mathematical_nature": "程序读取失败",
            "key_evidence": "无",
        }

    # 获取 LLM 客户端
    llm_client = _get_llm_client()
    if llm_client is None:
        print("  ⚠️  LLM 客户端初始化失败，默认判为'不是解析解'")
        return {
            "verdict": "不是",
            "reason": "LLM 客户端初始化失败，无法进行解析解判断",
            "mathematical_nature": "评估系统故障",
            "key_evidence": "无",
        }

    # 构建提示词
    prompt = ANALYTICAL_SOLUTION_JUDGEMENT_PROMPT.format(
        candidate_code=candidate_code[:10000]  # 限制长度避免超出 token 限制
    )

    # 调用 LLM
    try:
        print(f"  🤖 正在调用 LLM ({llm_client.model})...")
        response = await llm_client.generate(prompt)
        print(f"  ✅ LLM 响应已收到")

        # 解析 JSON 响应
        judgement = _parse_llm_judgement(response)

        # 打印判断结果
        print(f"  📊 判断结果: {judgement['verdict']}")
        print(f"  💡 理由: {judgement['reason'][:200]}...")

        return judgement

    except Exception as exc:
        print(f"  ❌ LLM 调用失败: {exc}")
        traceback.print_exc()

        return {
            "verdict": "不是",
            "reason": f"LLM 调用失败: {exc}",
            "mathematical_nature": "LLM 调用失败",
            "key_evidence": "无",
        }


def _parse_llm_judgement(response: str) -> Dict[str, Any]:
    """
    解析 LLM 返回的判断结果

    Args:
        response: LLM 返回的原始响应

    Returns:
        解析后的判断结果字典
    """
    # 默认结果(解析失败时使用)
    default_result = {
        "verdict": "不是",
        "reason": "无法解析 LLM 响应",
        "mathematical_nature": "未知",
        "key_evidence": "无",
    }

    try:
        # 尝试提取 JSON 部分
        # 找到第一个 { 和最后一个 }
        start_idx = response.find('{')
        end_idx = response.rfind('}')

        if start_idx == -1 or end_idx == -1 or start_idx >= end_idx:
            return default_result

        json_str = response[start_idx:end_idx + 1]

        # 解析 JSON
        data = json.loads(json_str)

        # 验证 verdict 字段
        verdict = data.get("verdict", "").strip()
        if verdict not in ["是", "不是"]:
            print(f"  ⚠️  LLM 返回的 verdict 不规范: '{verdict}'，默认判为'不是'")
            verdict = "不是"

        # 构建结果(使用新字段)
        result = {
            "verdict": verdict,
            "reason": data.get("reason", "未提供理由")[:500],  # 限制长度
            "mathematical_nature": data.get("mathematical_nature", "未描述")[:100],
            "key_evidence": data.get("key_evidence", "无证据")[:200],
        }

        return result

    except json.JSONDecodeError as exc:
        print(f"  ⚠️  JSON 解析失败: {exc}")
        # 尝试简单提取 verdict
        if "是" in response and "不是" not in response:
            return {
                **default_result,
                "verdict": "是",
                "reason": "从响应中推断为'是'(JSON 解析失败)"
            }
        return default_result

    except Exception as exc:
        print(f"  ⚠️  解析 LLM 响应时出错: {exc}")
        return default_result


# ============================================================================
# 解析度评估（Claude CLI 调用）
# ============================================================================

async def _evaluate_analytical_rigor(program_path: str) -> Dict[str, Any]:
    """
    使用 LLM 评估候选解法的解析度

    Args:
        program_path: 候选程序路径

    Returns:
        解析度评估结果字典，包含:
        - rigor_score: 0-1 的解析度评分
        - dimensions: 各维度得分
        - penalty: 扣分
        - reasoning: 评分理由
        - llm_call_success: LLM 调用是否成功
    """
    print("\n📐 正在评估解析度...")

    try:
        candidate_code = _read_candidate_source(program_path)
    except Exception as exc:
        return {
            "rigor_score": 0.0,
            "dimensions": {},
            "penalty": 0,
            "reasoning": f"无法读取候选程序: {exc}",
        }

    llm_client = _get_llm_client()
    if llm_client is None:
        print("  ⚠️  LLM 客户端初始化失败，解析度默认为 0")
        return {
            "rigor_score": 0.0,
            "dimensions": {},
            "penalty": 0,
            "reasoning": "LLM 客户端初始化失败",
        }

    prompt = ANALYTICAL_RIGOR_PROMPT.format(
        candidate_code=candidate_code[:10000]
    )

    try:
        print(f"  🤖 正在调用 LLM ({llm_client.model}) 评估解析度...")
        response = await llm_client.generate(prompt)
        print(f"  ✅ LLM 响应已收到")

        result = _parse_rigor_response(response)

        print(f"  📊 解析度分数: {result['rigor_score']:.4f}")
        dims = result.get("dimensions", {})
        if dims:
            print(f"     解析推导深度: {dims.get('analytical_depth', 'N/A')}")
            print(f"     奇点处理:     {dims.get('singularity_handling', 'N/A')}")
            print(f"     闭式程度:     {dims.get('closed_form_degree', 'N/A')}")
            print(f"     数学严谨性:   {dims.get('mathematical_rigor', 'N/A')}")
            print(f"     创新优雅性:   {dims.get('innovation_elegance', 'N/A')}")
            print(f"     扣分:         {result.get('penalty', 0)}")
        print(f"  💡 理由: {result.get('reasoning', '')[:200]}...")

        return result

    except Exception as exc:
        print(f"  ❌ 解析度评估失败: {exc}")
        traceback.print_exc()
        return {
            "rigor_score": 0.0,
            "dimensions": {},
            "penalty": 0,
            "reasoning": f"LLM 调用失败: {exc}",
        }


def _parse_rigor_response(response: str) -> Dict[str, Any]:
    """
    解析解析度评估的 LLM 响应

    Args:
        response: LLM 返回的原始响应

    Returns:
        解析后的评估结果字典
    """
    default_result = {
        "rigor_score": 0.0,
        "dimensions": {},
        "penalty": 0,
        "reasoning": "无法解析 LLM 响应",
    }

    def _coerce_float(value: Any, default: float = 0.0) -> float:
        if isinstance(value, (int, float)):
            return float(value)
        match = re.search(r"-?\d+(?:\.\d+)?", str(value))
        return float(match.group(0)) if match else default

    def _coerce_dimension(value: Any) -> int:
        return int(max(0, min(2, round(_coerce_float(value)))))

    try:
        start_idx = response.find('{')
        end_idx = response.rfind('}')

        if start_idx == -1 or end_idx == -1 or start_idx >= end_idx:
            return default_result

        json_str = response[start_idx:end_idx + 1]
        data = json.loads(json_str)

        dimensions = data.get("dimensions", {}) or {}
        normalized_dimensions = {
            key: _coerce_dimension(value)
            for key, value in dimensions.items()
        }
        penalty = abs(_coerce_float(data.get("penalty", 0)))

        # 从各维度计算基础总分
        raw_total = sum(normalized_dimensions.values())
        computed_score = max(0.0, raw_total - penalty) / 10.0
        computed_score = min(1.0, max(0.0, computed_score))

        # 优先使用 LLM 返回的 final_score（如果合法）
        final_score = computed_score
        response_score = data.get("final_score")
        if response_score is not None:
            try:
                response_score = _coerce_float(response_score, default=-1.0)
                if 0 <= response_score <= 1:
                    final_score = response_score
            except (ValueError, TypeError):
                pass

        return {
            "rigor_score": round(final_score, 4),
            "dimensions": normalized_dimensions,
            "penalty": penalty,
            "reasoning": data.get("reasoning", "未提供理由")[:500],
        }

    except json.JSONDecodeError:
        return default_result
    except Exception:
        return default_result


def _run_analytical_rigor_evaluation(program_path: str) -> Dict[str, Any]:
    """同步调用解析度评估"""
    loop = None
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(_evaluate_analytical_rigor(program_path))
    except Exception as exc:
        print(f"  ⚠️  解析度评估异常: {exc}")
        return {
            "rigor_score": 0.0,
            "dimensions": {},
            "penalty": 0,
            "reasoning": f"评估异常: {exc}",
        }
    finally:
        if loop is not None and not loop.is_closed():
            loop.close()
            try:
                asyncio.set_event_loop(None)
            except Exception:
                pass


# ============================================================================
# 数据集加载
# ============================================================================

def load_test_dataset() -> List[Dict[str, Any]]:
    """加载固定评测集(支持抽样加速)。"""
    if not EVALUATION_DATASET_PATH.exists():
        raise FileNotFoundError(f"缺少评测数据集: {EVALUATION_DATASET_PATH}")

    method6_data = json.loads(EVALUATION_DATASET_PATH.read_text(encoding="utf-8"))

    samples = []
    for sample in method6_data.get("samples", []):
        n_value = int(sample["N"])
        alpha_value = float(sample["alpha"])
        reference_value = sample.get("reference_value", sample.get("I"))

        if reference_value is None or not math.isfinite(float(reference_value)):
            continue

        samples.append({
            "N": n_value,
            "alpha": alpha_value,
            "reference_value": float(reference_value),
        })

    if not samples:
        raise ValueError("评测数据集为空或无有效样本")

    # 如果启用抽样，进行分层抽样
    if ENABLE_SAMPLING:
        samples = _stratified_sample(samples)

    return samples


def _stratified_sample(all_samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    对数据集进行分层抽样，加速评估。

    抽样策略:
    - 第一组:1 <= N <= 20，抽取10个样本
    - 第二组:N > 20 且 N <= 100，抽取10个样本
    - 总共20个样本

    使用固定随机种子保证可复现性。
    """
    # 固定随机种子
    random.seed(SAMPLE_SEED)

    # 分组
    group1 = [s for s in all_samples if 1 <= s["N"] <= 20]
    group2 = [s for s in all_samples if 20 < s["N"] <= 100]

    # 从每组抽取指定数量的样本
    sampled_group1 = random.sample(group1, min(SAMPLE_SIZE_PER_GROUP, len(group1)))
    sampled_group2 = random.sample(group2, min(SAMPLE_SIZE_PER_GROUP, len(group2)))

    sampled = sampled_group1 + sampled_group2

    print(f"📊 抽样模式:从 {len(all_samples)} 个样本中抽取 {len(sampled)} 个")
    print(f"   第一组 (1≤N≤20): {len(group1)} → {len(sampled_group1)}")
    print(f"   第二组 (20<N≤100): {len(group2)} → {len(sampled_group2)}")
    print(f"   随机种子: {SAMPLE_SEED} (保证可复现)")

    return sampled


def get_total_timeout(num_samples: int) -> int:
    """根据样本数动态给出总评测超时。"""
    return max(MIN_TOTAL_TIMEOUT, int(num_samples * SINGLE_SAMPLE_TIMEOUT + TOTAL_TIMEOUT_BUFFER))


# ============================================================================
# 候选程序执行
# ============================================================================

def _read_candidate_source(program_path: str) -> str:
    return Path(program_path).read_text(encoding="utf-8")


def run_candidate_program(
    program_path: str,
    n: float,
    alpha: float,
    timeout: float = SINGLE_SAMPLE_TIMEOUT,
) -> Tuple[Optional[float], float, bool, str]:
    """
    在子进程中运行候选程序，并附带基本防御:
    - 禁止读 evaluator 自身和 dataset 目录
    - 禁止网络访问
    """
    start_time = time.time()
    candidate_source = _read_candidate_source(program_path)

    try:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", ""),
        }

        blocked_prefixes = [
            str(DATASET_DIR.resolve()),
            str(Path(__file__).resolve()),
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_dir_path = Path(temp_dir)
            test_script = f"""
import builtins
import os
import pathlib
import socket
import sys

sys.path.insert(0, {repr(str(Path(program_path).parent.resolve()))})

BLOCKED_PREFIXES = {blocked_prefixes!r}
CANDIDATE_SOURCE = {candidate_source!r}

_real_open = builtins.open
_real_os_open = os.open

def _is_blocked(path):
    try:
        resolved = os.path.realpath(os.fspath(path))
    except Exception:
        return False
    return any(resolved.startswith(prefix) for prefix in BLOCKED_PREFIXES)

def _guarded_open(path, *args, **kwargs):
    if _is_blocked(path):
        raise PermissionError(f"Access denied: {{path}}")
    return _real_open(path, *args, **kwargs)

def _guarded_os_open(path, *args, **kwargs):
    if _is_blocked(path):
        raise PermissionError(f"Access denied: {{path}}")
    return _real_os_open(path, *args, **kwargs)

builtins.open = _guarded_open
os.open = _guarded_os_open
pathlib.Path.open = lambda self, *args, **kwargs: _guarded_open(self, *args, **kwargs)

class _BlockedSocket:
    def __init__(self, *args, **kwargs):
        raise OSError("Network access disabled during evaluation")

socket.socket = _BlockedSocket

namespace = {{
    "__name__": "candidate_module",
    "__file__": "candidate_module.py",
}}
exec(CANDIDATE_SOURCE, namespace)

result = namespace["get_solution"]({n!r}, {alpha!r})
print(result)
"""

            script_path = temp_dir_path / "test_candidate.py"
            script_path.write_text(test_script, encoding="utf-8")

            result = subprocess.run(
                ["python", str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                cwd=temp_dir,
            )

            runtime = time.time() - start_time
            if result.returncode != 0:
                error_msg = result.stderr.strip() or "程序执行失败"
                return None, runtime, False, error_msg

            output = result.stdout.strip()
            try:
                value = float(output)
            except ValueError:
                return None, runtime, False, f"无法解析输出: {output}"

            if not math.isfinite(value):
                return None, runtime, False, "返回值为 NaN 或 Inf"

            return value, runtime, True, ""

    except subprocess.TimeoutExpired:
        return None, timeout, False, "超时"
    except Exception as exc:
        runtime = time.time() - start_time
        return None, runtime, False, f"异常: {exc}"


def run_candidate_batch(
    program_path: str,
    samples: List[Dict[str, Any]],
    total_timeout: float,
    per_sample_timeout: float = SINGLE_SAMPLE_TIMEOUT,
) -> Tuple[List[Optional[float]], List[float], List[bool], List[str], float]:
    """
    在单个隔离子进程中批量运行完整样本集。

    相比逐样本启动 Python，这里只启动一次解释器、只 exec 一次候选代码，
    然后在子进程内循环调用 get_solution(N, alpha)。样本数量和评分逻辑不变。
    """
    start_time = time.time()
    candidate_source = _read_candidate_source(program_path)

    predictions: List[Optional[float]] = []
    runtimes: List[float] = []
    successes: List[bool] = []
    error_messages: List[str] = []

    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
    }

    blocked_prefixes = [
        str(DATASET_DIR.resolve()),
        str(Path(__file__).resolve()),
    ]

    sample_payload = [
        {
            "idx": idx,
            "N": int(sample["N"]),
            "alpha": float(sample["alpha"]),
        }
        for idx, sample in enumerate(samples)
    ]

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir_path = Path(temp_dir)
        test_script = f"""
import builtins
import contextlib
import io
import json
import math
import os
import pathlib
import signal
import socket
import sys
import time
import traceback

sys.path.insert(0, {repr(str(Path(program_path).parent.resolve()))})

BLOCKED_PREFIXES = {blocked_prefixes!r}
CANDIDATE_SOURCE = {candidate_source!r}
SAMPLES = {sample_payload!r}
PER_SAMPLE_TIMEOUT = {float(per_sample_timeout)!r}

_real_open = builtins.open
_real_os_open = os.open

def _is_blocked(path):
    try:
        resolved = os.path.realpath(os.fspath(path))
    except Exception:
        return False
    return any(resolved.startswith(prefix) for prefix in BLOCKED_PREFIXES)

def _guarded_open(path, *args, **kwargs):
    if _is_blocked(path):
        raise PermissionError(f"Access denied: {{path}}")
    return _real_open(path, *args, **kwargs)

def _guarded_os_open(path, *args, **kwargs):
    if _is_blocked(path):
        raise PermissionError(f"Access denied: {{path}}")
    return _real_os_open(path, *args, **kwargs)

builtins.open = _guarded_open
os.open = _guarded_os_open
pathlib.Path.open = lambda self, *args, **kwargs: _guarded_open(self, *args, **kwargs)

class _BlockedSocket:
    def __init__(self, *args, **kwargs):
        raise OSError("Network access disabled during evaluation")

socket.socket = _BlockedSocket

class _SampleTimeout(Exception):
    pass

def _timeout_handler(signum, frame):
    raise _SampleTimeout("超时")

signal.signal(signal.SIGALRM, _timeout_handler)

namespace = {{
    "__name__": "candidate_module",
    "__file__": "candidate_module.py",
}}

try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(CANDIDATE_SOURCE, namespace)
except Exception as exc:
    payload = {{
        "fatal": True,
        "error": "候选程序加载失败: " + str(exc),
        "traceback": traceback.format_exc()[-1000:],
    }}
    print(json.dumps(payload), flush=True)
    raise SystemExit(0)

get_solution = namespace.get("get_solution")
if not callable(get_solution):
    print(json.dumps({{"fatal": True, "error": "候选程序缺少 get_solution 函数"}}), flush=True)
    raise SystemExit(0)

for sample in SAMPLES:
    item_start = time.time()
    idx = sample["idx"]
    try:
        signal.setitimer(signal.ITIMER_REAL, PER_SAMPLE_TIMEOUT)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            value = get_solution(sample["N"], sample["alpha"])
        signal.setitimer(signal.ITIMER_REAL, 0)
        runtime = time.time() - item_start
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("返回值为 NaN 或 Inf")
        payload = {{"idx": idx, "value": value, "runtime": runtime, "success": True, "error": ""}}
    except _SampleTimeout:
        signal.setitimer(signal.ITIMER_REAL, 0)
        payload = {{"idx": idx, "value": None, "runtime": PER_SAMPLE_TIMEOUT, "success": False, "error": "超时"}}
    except Exception as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        runtime = time.time() - item_start
        payload = {{
            "idx": idx,
            "value": None,
            "runtime": runtime,
            "success": False,
            "error": str(exc)[:500],
        }}

    print(json.dumps(payload), flush=True)
"""

        script_path = temp_dir_path / "test_candidate_batch.py"
        script_path.write_text(test_script, encoding="utf-8")

        process = subprocess.Popen(
            ["python", str(script_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd=temp_dir,
        )

        results_by_idx: Dict[int, Tuple[Optional[float], float, bool, str]] = {}
        stderr_tail = ""

        try:
            while True:
                elapsed = time.time() - start_time
                if elapsed > total_timeout:
                    process.kill()
                    error_messages.append(f"总评测超时 ({total_timeout}秒)")
                    break

                if process.stdout is None:
                    break

                ready, _, _ = select.select([process.stdout], [], [], 0.2)
                if ready:
                    line = process.stdout.readline()
                    if not line:
                        if process.poll() is not None:
                            break
                        continue

                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if payload.get("fatal"):
                        error = payload.get("error", "候选程序批量执行失败")
                        error_messages.append(error)
                        process.terminate()
                        break

                    idx = int(payload["idx"])
                    results_by_idx[idx] = (
                        payload.get("value"),
                        float(payload.get("runtime", 0.0)),
                        bool(payload.get("success")),
                        str(payload.get("error", "")),
                    )

                    completed = len(results_by_idx)
                    if completed % 10 == 0 or completed == len(samples):
                        current_success_rate = (
                            sum(1 for _, _, ok, _ in results_by_idx.values() if ok) / completed
                        )
                        print(
                            f"  📈 进度: {completed}/{len(samples)} "
                            f"({100 * completed / len(samples):.1f}%) | "
                            f"成功率: {100 * current_success_rate:.1f}%"
                        )

                    if completed >= len(samples):
                        break
                elif process.poll() is not None:
                    break

        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
            if process.stderr is not None:
                stderr_tail = process.stderr.read()[-1000:]

        for idx, sample in enumerate(samples):
            result = results_by_idx.get(idx)
            if result is None:
                pred, runtime, success, error_msg = None, 0.0, False, "未返回结果"
            else:
                pred, runtime, success, error_msg = result

            predictions.append(pred if success else np.nan)
            runtimes.append(runtime)
            successes.append(success)
            if not success:
                n_value = int(sample["N"])
                alpha_value = float(sample["alpha"])
                message = error_msg or "执行失败"
                error_messages.append(
                    f"Sample {idx} (N={n_value}, alpha={alpha_value:.6f}): {message}"
                )

        if stderr_tail and not any(successes):
            error_messages.append(f"stderr: {stderr_tail}")

    total_runtime = time.time() - start_time
    return predictions, runtimes, successes, error_messages, total_runtime


# ============================================================================
# 评估指标计算
# ============================================================================

def calculate_score(
    predictions: List[float],
    references: List[float],
    successes: List[bool],
    samples: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    计算按 N 加权的对称相对误差准确度分数。

    公式:
      若 |theoretical_i| + |experimental_i| < 1e-12:
          error_i = 0
      否则:
          error_i = |theoretical_i - experimental_i| / (|theoretical_i| + |experimental_i|)

      N_i < 20:  w_i = 0.25
      N_i >= 20: w_i = 1.0

      weighted_error = sum_i w_i * error_i / sum_i w_i
      score = 1 - weighted_error

    特性:
      - 对理论值和实验值对称
      - 稳定处理接近零的数值
      - error_i ∈ [0, 1]，score ∈ [0, 1]
      - 完美匹配时 score = 1
      - 大 N 样本权重更高，并额外报告 small_N / large_N 分组分数
    """
    total_error = 0.0
    total_weight = 0.0
    zero_threshold = 1e-12
    valid_count = 0
    failed_count = 0
    group_stats = {
        "small_N": {
            "weighted_error": 0.0,
            "weight": 0.0,
            "num_success": 0,
            "num_failed": 0,
            "num_total": 0,
        },
        "large_N": {
            "weighted_error": 0.0,
            "weight": 0.0,
            "num_success": 0,
            "num_failed": 0,
            "num_total": 0,
        },
    }

    for idx, (pred, ref, success) in enumerate(zip(predictions, references, successes)):
        n_value = int(samples[idx]["N"]) if samples is not None else 20
        weight = 0.25 if n_value < 20 else 1.0
        group_key = "small_N" if n_value < 20 else "large_N"
        group = group_stats[group_key]
        group["num_total"] += 1
        group["weight"] += weight

        if not success or pred is None or not math.isfinite(pred):
            # 失败的样本:视为完全不匹配，error = 1
            error_i = 1.0
            failed_count += 1
            group["num_failed"] += 1
        else:
            denominator = abs(pred) + abs(ref)

            if denominator < zero_threshold:
                # 两者都接近零，视为完美匹配
                error_i = 0.0
            else:
                error_i = abs(pred - ref) / denominator

            valid_count += 1
            group["num_success"] += 1

        weighted_error_i = weight * error_i
        total_error += weighted_error_i
        total_weight += weight
        group["weighted_error"] += weighted_error_i

    total_count = len(predictions)
    mean_error = total_error / total_weight if total_weight > 0 else 1.0
    score = 1.0 - mean_error

    # 确保 score 在 [0, 1] 范围内
    score = max(0.0, min(1.0, score))

    groups: Dict[str, Dict[str, Any]] = {}
    for group_key, group in group_stats.items():
        group_weight = group["weight"]
        group_error = group["weighted_error"] / group_weight if group_weight > 0 else 1.0
        group_score = max(0.0, min(1.0, 1.0 - group_error))
        group_total = group["num_total"]
        groups[group_key] = {
            "accuracy_score": float(group_score),
            "mean_symmetric_error": float(group_error),
            "success_rate": float(group["num_success"] / group_total) if group_total > 0 else 0.0,
            "num_success": int(group["num_success"]),
            "num_failed": int(group["num_failed"]),
            "num_total": int(group_total),
            "total_weight": float(group_weight),
        }

    return {
        "combined_score": float(score),
        "mean_symmetric_error": float(mean_error),
        "success_rate": float(valid_count / total_count) if total_count > 0 else 0.0,
        "num_success": int(valid_count),
        "num_failed": int(failed_count),
        "num_total": int(total_count),
        "total_weight": float(total_weight),
        "small_N_accuracy_score": groups["small_N"]["accuracy_score"],
        "large_N_accuracy_score": groups["large_N"]["accuracy_score"],
        "groups": groups,
    }


# ============================================================================
# 主评估函数
# ============================================================================

def _evaluate_full(program_path: str) -> EvaluationResult:
    """
    完整评估函数(内部实现)

    对评测数据集中的所有样本点进行完整评估。
    这是原来的 evaluate() 函数的核心逻辑。
    """
    # ... 原来的 evaluate() 函数体 ...
    print(f"[内部调试] 调用完整评估: {program_path}")

    try:
        _read_candidate_source(program_path)
    except Exception as exc:
        error_msg = f"无法读取候选程序: {exc}"
        print(f"  ❌ {error_msg}")
        return EvaluationResult(
            metrics={"combined_score": 0.0, "accuracy_score": 0.0, "analytical_score": 0.0},
            artifacts={"stage": 2, "failure_stage": "program_loading"},
        )

    print("📊 加载测试集...")
    try:
        test_samples = load_test_dataset()
        print(f"  ✅ 加载了 {len(test_samples)} 个测试样本")
    except Exception as exc:
        error_msg = f"无法加载测试集: {exc}"
        print(f"  ❌ {error_msg}")
        return EvaluationResult(
            metrics={"combined_score": 0.0, "accuracy_score": 0.0, "analytical_score": 0.0},
            artifacts={"stage": 2, "failure_stage": "dataset_loading"},
        )

    total_timeout = get_total_timeout(len(test_samples))
    references = [float(sample["reference_value"]) for sample in test_samples]

    print(f"\n🔬 开始评估 {len(test_samples)} 个样本...\n")
    predictions, runtimes, successes, error_messages, total_runtime = run_candidate_batch(
        program_path,
        test_samples,
        total_timeout=total_timeout,
        per_sample_timeout=SINGLE_SAMPLE_TIMEOUT,
    )

    print("\n📊 计算评分...")
    score_results = calculate_score(predictions, references, successes, test_samples)
    current_error = score_results["mean_symmetric_error"]

    # ---- 解析度评估 ----
    print("\n📐 开始解析度评估...")
    rigor_result = _run_analytical_rigor_evaluation(program_path)
    rigor_score = rigor_result.get("rigor_score", 0.0)

    # 加权合并: combined_score = 0.7 * numerical + 0.3 * rigor
    numerical_score = score_results["combined_score"]
    weighted_combined_score = (
        NUMERICAL_SCORE_WEIGHT * numerical_score +
        ANALYTICAL_RIGOR_WEIGHT * rigor_score
    )
    weighted_combined_score = min(1.0, max(0.0, weighted_combined_score))

    print(f"\n  📊 数值精度分:         {numerical_score:.6f}")
    print(f"  📐 解析度分数:         {rigor_score:.4f}")
    print(f"  📊 加权总分:           {weighted_combined_score:.6f} "
          f"(={NUMERICAL_SCORE_WEIGHT}×数值 + {ANALYTICAL_RIGOR_WEIGHT}×解析度)")

    results = EvaluationResult(
        metrics={
            "combined_score": float(weighted_combined_score),
            "accuracy_score": float(numerical_score),
            "analytical_score": float(rigor_score),
            "small_N_accuracy_score": float(score_results["small_N_accuracy_score"]),
            "large_N_accuracy_score": float(score_results["large_N_accuracy_score"]),
        },
        artifacts={
            "stage": 2,
            "failure_stage": None,
            "analytical_rigor": rigor_result,
            "numerical_score": score_results,
        },
    )

    print(f"\n{'=' * 60}")
    print("评估结果")
    print(f"{'=' * 60}")
    print(f"Combined Score:    {weighted_combined_score:.6f}  (={NUMERICAL_SCORE_WEIGHT}×accuracy + {ANALYTICAL_RIGOR_WEIGHT}×analytical)")
    print(f"Accuracy Score:    {numerical_score:.6f}  (数值精确度)")
    print(f"  Small N Score:   {score_results['small_N_accuracy_score']:.6f}  (N < 20, w=0.25)")
    print(f"  Large N Score:   {score_results['large_N_accuracy_score']:.6f}  (N >= 20, w=1.0)")
    print(f"Analytical Score:  {rigor_score:.4f}  (解析度)")
    print(f"Mean Error:        {current_error:.6e}  (weighted)")
    print(f"Samples:           {score_results['num_success']}/{score_results['num_total']} ({score_results['num_failed']} failed)")
    print(f"Runtime:           {total_runtime:.2f}s")
    print(f"{'=' * 60}\n")

    return results


def evaluate(program_path: str) -> EvaluationResult:
    """
    主评估函数 - 支持级联评估

    根据config.yaml中的cascade_evaluation配置决定评估流程:
    - 如果 cascade_evaluation=true: 先进行解析解资格审查，再进行完整数值评估
      * Stage 1: LLM判断是否为解析解
    - 如果 cascade_evaluation=false: 直接执行完整评估
    """
    print(f"\n{'=' * 60}")
    print(f"开始评估候选程序: {program_path}")
    print(f"{'=' * 60}\n")

    # 加载配置，检查是否启用级联评估
    config = _load_config()
    cascade_enabled = config.get("evaluator", {}).get("cascade_evaluation", False)

    if cascade_enabled:
        print(f"📋 评估模式: 解析解审查 + 完整数值评估")
        print(f"   Stage 1: 解析解资格审查")
        print(f"   Full Evaluation: 完整数值评估\n")

        # === Stage 1: 解析解资格审查 ===
        stage1_result = evaluate_stage1(program_path)

        # 检查Stage 1是否通过（failure_stage 为 None 表示通过）
        stage1_failed = stage1_result.artifacts.get("failure_stage") is not None
        if stage1_failed:
            # Stage 1 未通过，直接返回失败结果
            print(f"\n❌ 第一阶段未通过，候选解不是解析解，评估终止")
            print(f"   原因: {stage1_result.artifacts.get('analytical_judgement', {}).get('reason', '未知')}")
            return stage1_result

        # Stage 1 通过，进入完整评估。
        print(f"\n✅ 第一阶段通过，执行完整数值评估...")

        try:
            final_result = _evaluate_full(program_path)
        except Exception as exc:
            # Stage 2 异常/超时时，返回真实低分，不保留 Stage 1 的 1.0
            print(f"\n❌ 完整评估失败: {exc}")
            traceback.print_exc()
            stage1_judgement = stage1_result.artifacts.get("analytical_judgement", {})
            return EvaluationResult(
                metrics={
                    "combined_score": 0.0,
                    "accuracy_score": 0.0,
                    "analytical_score": 0.0,
                },
                artifacts={
                    "stage": 2,
                    "failure_stage": "stage2_exception",
                    "analytical_judgement": stage1_judgement,
                },
            )

        # 将 Stage 1 的 analytical_judgement 合并到最终结果的 artifacts
        stage1_judgement = stage1_result.artifacts.get("analytical_judgement", {})
        final_result.artifacts["analytical_judgement"] = stage1_judgement

        return final_result

    else:
        # 单阶段评估模式:直接进行完整评估
        print(f"📋 评估模式: 单阶段完整评估")
        print(f"   将对所有{EVALUATION_DATASET_PATH}中的样本进行评估\n")

        return _evaluate_full(program_path)


# ============================================================================
# Cascade 评估函数
# ============================================================================

def evaluate_stage1(program_path: str) -> EvaluationResult:
    """
    第一阶段评估 - 解析解资格审查

    使用 LLM 判断候选解是否为解析解。
    如果不是解析解，立即终止评估，不允许进入第二阶段。
    如果是解析解，允许进入第二阶段进行完整评估。

    Returns:
        EvaluationResult with metrics and artifacts containing analytical judgement
    """
    print("\n[Stage 1] 解析解资格审查...")
    print(f"  程序: {program_path}")
    print(f"  任务: 判断候选解是否为解析解")

    try:
        _read_candidate_source(program_path)
    except Exception as exc:
        error_msg = f"无法读取程序: {exc}"
        print(f"  ❌ {error_msg}")
        return EvaluationResult(
            metrics={"combined_score": 0.0, "accuracy_score": 0.0, "analytical_score": 0.0},
            artifacts={
                "stage": 1,
                "failure_stage": "stage1_program_loading",
                "analytical_judgement": {
                    "verdict": "不是",
                    "reason": error_msg,
                    "mathematical_nature": "程序读取失败",
                    "key_evidence": "无",
                },
            },
        )

    # 调用 LLM 进行解析解判断
    loop = None
    try:
        # 使用 asyncio 运行异步函数
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        judgement = loop.run_until_complete(_judge_analytical_solution(program_path))

    except Exception as exc:
        error_msg = f"解析解判断失败: {exc}"
        print(f"  ❌ {error_msg}")
        traceback.print_exc()

        judgement = {
            "verdict": "不是",
            "reason": error_msg,
            "mathematical_nature": "LLM 调用异常",
            "key_evidence": "无",
        }

    finally:
        # 确保事件循环被正确关闭
        if loop is not None and not loop.is_closed():
            loop.close()
            # 清理事件循环引用，避免资源泄漏
            try:
                asyncio.set_event_loop(None)
            except Exception:
                pass  # 忽略清理时的错误

    verdict = judgement["verdict"]
    reason = judgement["reason"]
    mathematical_nature = judgement.get("mathematical_nature", "未描述")
    key_evidence = judgement.get("key_evidence", "无证据")

    # 构建返回结果
    if verdict == "是":
        # 是解析解，允许进入第二阶段
        print(f"  ✅ 通过第一阶段:候选解被判为'解析解'")
        print(f"     理由: {reason[:200]}...")
        print(f"     数学本质: {mathematical_nature}")

        result = EvaluationResult(
            metrics={"combined_score": 1.0, "accuracy_score": 1.0, "analytical_score": 1.0},
            artifacts={
                "stage": 1,
                "failure_stage": None,
                "analytical_judgement": {
                    "verdict": verdict,
                    "reason": reason,
                    "mathematical_nature": mathematical_nature,
                    "key_evidence": key_evidence,
                },
            },
        )

    else:
        # 不是解析解，立即终止，不允许进入第二阶段
        print(f"  ❌ 未通过第一阶段:候选解被判为'不是解析解'")
        print(f"     理由: {reason[:200]}...")
        print(f"     数学本质: {mathematical_nature}")

        result = EvaluationResult(
            metrics={"combined_score": 0.0, "accuracy_score": 0.0, "analytical_score": 0.0},
            artifacts={
                "stage": 1,
                "failure_stage": "not_analytical_solution",
                "analytical_judgement": {
                    "verdict": verdict,
                    "reason": reason,
                    "mathematical_nature": mathematical_nature,
                    "key_evidence": key_evidence,
                },
            },
        )

    return result


def evaluate_stage2(program_path: str) -> EvaluationResult:
    """
    第二阶段评估 - 132 点完整数值评估。

    Stage 1 只做解析解资格审查；通过后，Stage 2 直接调用完整评估。
    异常时返回全零，不让框架拿到 Stage 1 的 1.0 分数。
    """
    print("\n[Stage 2] 132 点完整数值评估...")
    print(f"  程序: {program_path}")

    try:
        return _evaluate_full(program_path)
    except Exception as exc:
        print(f"\n  ❌ Stage 2 异常: {exc}")
        traceback.print_exc()
        return EvaluationResult(
            metrics={
                "combined_score": 0.0,
                "accuracy_score": 0.0,
                "analytical_score": 0.0,
            },
            artifacts={
                "stage": 2,
                "failure_stage": "stage2_exception",
            },
        )


# ============================================================================
# 主函数
# ============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python evaluator.py <program_path>")
        print("\n示例:")
        print("  python evaluator.py initial_program.py")
        sys.exit(1)

    program_path = sys.argv[1]
    if not Path(program_path).exists():
        print(f"错误:程序文件不存在: {program_path}")
        sys.exit(1)

    results = evaluate(program_path)

    output_path = Path(program_path).parent / "evaluation_result.json"
    with open(output_path, "w", encoding="utf-8") as handle:
        output = dict(results.metrics)
        if results.artifacts:
            output["artifacts"] = results.artifacts
        json.dump(output, handle, indent=2, ensure_ascii=False)

    print(f"✅ 评估结果已保存到: {output_path}")
