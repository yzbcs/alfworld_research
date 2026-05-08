"""
MoA-Evo-T2S 完整效果评估脚本

对比:
1. Direct: 单Agent直接回答
2. MoA: 3 Proposers + Aggregator
3. Trace2Skill-S: 单Agent轨迹 + 单Analyst
4. MoA-Evo-T2S: MoA轨迹 + A×MoA
"""

import sys
import os
import json
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from moa_evo_t2s import (
    LLMClient, MoAProposer, MoAAggregator, MoAEvoT2S,
    Trajectory, SkillPatch, SkillGraphNode, SkillGraphEdge
)
from benchmark_loader import ClawBenchLoader


@dataclass
class EvaluationResult:
    """评估结果"""
    method: str
    total_tasks: int
    success_count: int
    failed_count: int
    total_tokens: int
    total_patches: int
    avg_confidence: float
    skill_graph_nodes: int
    skill_graph_edges: int
    trajectories: List[Dict] = field(default_factory=list)


class DirectAgent:
    """Direct基线: 单Agent直接回答"""
    def __init__(self, client: LLMClient):
        self.client = client

    def run(self, task: Dict) -> tuple[bool, int, str]:
        prompt = task.get("instruction", "")
        system = "You are a helpful assistant. Answer the question directly."

        response, tokens = self.client.call(system, prompt, max_tokens=512, temperature=0.3)

        # 判断成功: 不包含错误指示词
        success = not any(err in response.lower() for err in ["error", "failed", "cannot", "unable"])

        return success, tokens, response


class MoABaseline:
    """MoA基线: 3 Proposers + Aggregator (无技能)"""
    def __init__(self, client: LLMClient):
        self.client = client
        self.proposers = [
            MoAProposer(f"P{i}", sys, client)
            for i, sys in enumerate([
                "You are Proposer A. Focus on extracting the most relevant evidence and propose a concise answer.",
                "You are Proposer B. Decompose the problem into steps, then propose a concise answer.",
                "You are Proposer C. Be conservative, check for ambiguity, and propose a concise answer only if supported.",
            ])
        ]
        self.aggregator = MoAAggregator(
            "You are the final aggregator. Pick or synthesize the best final answer.",
            client
        )

    def run(self, task: Dict) -> tuple[bool, int, str]:
        prompt = task.get("instruction", "")

        proposals = []
        for p in self.proposers:
            prop, _ = p.propose(prompt, max_tokens=256, temperature=0.6)
            proposals.append(prop)

        response, tokens = self.aggregator.aggregate(prompt, proposals, max_tokens=256)

        success = not any(err in response.lower() for err in ["error", "failed", "cannot", "unable"])

        return success, tokens, response


class Trace2SkillSingle:
    """Trace2Skill-S: 单Agent轨迹 + 单Analyst"""
    def __init__(self, client: LLMClient):
        self.client = client

    def run(self, task: Dict) -> tuple[bool, int, str, List[SkillPatch]]:
        prompt = task.get("instruction", "")
        system = "You are a helpful assistant. Complete the task."

        # 单Agent生成轨迹
        response, tokens = self.client.call(system, prompt, max_tokens=512, temperature=0.3)

        # 判断成功
        success = not any(err in response.lower() for err in ["error", "failed", "cannot", "unable"])

        # 单Analyst分析
        patches = []
        if not success:
            analyst_prompt = f"""Analyze why this task failed:

Task: {prompt}

Result: {response}

Output JSON with failure_cause_items: {{"cause": "...", "location": "Error Prevention", "confidence": 0.0-1.0}}"""
            analysis, _ = self.client.call(analyst_prompt, "", max_tokens=256)

            # 简单解析
            import re
            cause_match = re.search(r'"cause":\s*"([^"]+)"', analysis)
            conf_match = re.search(r'"confidence":\s*([0-9.]+)', analysis)

            if cause_match:
                patches.append(SkillPatch(
                    patch_id=f"{task['id']}_error",
                    patch_type="error",
                    source_trajectory_id=task["id"],
                    domain=task.get("domain", "unknown"),
                    skill_location="Error Prevention",
                    content=cause_match.group(1),
                    confidence=float(conf_match.group(1)) if conf_match else 0.7,
                    rationale=""
                ))

        return success, tokens, response, patches


class MoAEvoT2SEvaluator(MoAEvoT2S):
    """MoA-Evo-T2S评估器"""
    def run_eval(self, tasks: List[Dict]) -> EvaluationResult:
        """只运行Stage 1生成轨迹，返回结果"""
        trajectories = self._generate_trajectories_moa(tasks, None, None)

        return EvaluationResult(
            method="MoA-Evo-T2S",
            total_tasks=len(trajectories),
            success_count=sum(1 for t in trajectories if t.success),
            failed_count=sum(1 for t in trajectories if not t.success),
            total_tokens=0,
            total_patches=0,
            avg_confidence=0.0,
            skill_graph_nodes=0,
            skill_graph_edges=0,
            trajectories=[{"task_id": t.task_id, "success": t.success, "domain": t.domain} for t in trajectories]
        )


def run_evaluation(
    tasks: List[Dict],
    methods: List[str] = ["Direct", "MoA", "Trace2Skill-S", "MoA-Evo-T2S"]
) -> Dict[str, EvaluationResult]:
    """运行评估"""
    results = {}

    for method in methods:
        print(f"\n{'='*60}")
        print(f"Running: {method}")
        print('='*60)

        client = LLMClient()

        if method == "Direct":
            agent = DirectAgent(client)
            successes, tokens = 0, 0
            for task in tasks:
                s, t, _ = agent.run(task)
                successes += s
                tokens += t
            results[method] = EvaluationResult(
                method=method,
                total_tasks=len(tasks),
                success_count=successes,
                failed_count=len(tasks) - successes,
                total_tokens=tokens,
                total_patches=0,
                avg_confidence=0.0,
                skill_graph_nodes=0,
                skill_graph_edges=0
            )

        elif method == "MoA":
            agent = MoABaseline(client)
            successes, tokens = 0, 0
            for task in tasks:
                s, t, _ = agent.run(task)
                successes += s
                tokens += t
            results[method] = EvaluationResult(
                method=method,
                total_tasks=len(tasks),
                success_count=successes,
                failed_count=len(tasks) - successes,
                total_tokens=tokens,
                total_patches=0,
                avg_confidence=0.0,
                skill_graph_nodes=0,
                skill_graph_edges=0
            )

        elif method == "Trace2Skill-S":
            agent = Trace2SkillSingle(client)
            successes, tokens, all_patches = 0, 0, []
            for task in tasks:
                s, t, _, patches = agent.run(task)
                successes += s
                tokens += t
                all_patches.extend(patches)
            results[method] = EvaluationResult(
                method=method,
                total_tasks=len(tasks),
                success_count=successes,
                failed_count=len(tasks) - successes,
                total_tokens=tokens,
                total_patches=len(all_patches),
                avg_confidence=sum(p.confidence for p in all_patches) / len(all_patches) if all_patches else 0.0,
                skill_graph_nodes=0,
                skill_graph_edges=0
            )

        elif method == "MoA-Evo-T2S":
            framework = MoAEvoT2SEvaluator(client)
            eval_result = framework.run_eval(tasks)

            # 继续运行Stage 2和3获取patches
            trajectories = framework._generate_trajectories_moa(tasks, None, None)
            failed_trajs = [t for t in trajectories if not t.success]
            success_trajs = [t for t in trajectories if t.success]

            all_patches = []
            for traj in failed_trajs:
                patches = framework._extract_patches_from_trajectory_moa(traj, "error")
                all_patches.extend(patches)
            for traj in success_trajs:
                patches = framework._extract_patches_from_trajectory_moa(traj, "success")
                all_patches.extend(patches)

            eval_result.total_patches = len(all_patches)
            eval_result.avg_confidence = sum(p.confidence for p in all_patches) / len(all_patches) if all_patches else 0.0

            # Stage 3
            framework._consolidate_patches(all_patches)
            eval_result.skill_graph_nodes = len(framework.skill_graph_nodes)
            eval_result.skill_graph_edges = len(framework.skill_graph_edges)

            results[method] = eval_result

        # 打印结果
        r = results[method]
        print(f"  Success: {r.success_count}/{r.total_tasks} ({100*r.success_count/r.total_tasks:.1f}%)")
        print(f"  Tokens: {r.total_tokens}")
        if r.total_patches > 0:
            print(f"  Patches: {r.total_patches}, Avg Confidence: {r.avg_confidence:.2f}")
            print(f"  Skill Graph: {r.skill_graph_nodes} nodes, {r.skill_graph_edges} edges")

    return results


def generate_visualization(results: Dict[str, EvaluationResult], output_path: str):
    """生成可视化HTML"""
    methods = list(results.keys())
    success_rates = [100 * results[m].success_count / results[m].total_tasks for m in methods]
    tokens = [results[m].total_tokens for m in methods]
    patches = [results[m].total_patches for m in methods]

    # 准备数据
    patch_data = []
    for m in methods:
        r = results[m]
        patch_data.append({
            "method": m,
            "success_rate": 100 * r.success_count / r.total_tasks if r.total_tasks > 0 else 0,
            "tokens": r.total_tokens,
            "patches": r.total_patches,
            "avg_confidence": r.avg_confidence,
            "skill_graph_nodes": r.skill_graph_nodes,
            "skill_graph_edges": r.skill_graph_edges,
        })

    html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MoA-Evo-T2S 效果评估</title>
    <script src="https://cdn.jsdelivr.net/npm/@observablehq/plot@0.6"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 1400px; margin: 0 auto; padding: 20px; background: #f5f5f5; }}
        h1 {{ color: #333; }} h2 {{ color: #666; border-bottom: 2px solid #667eea; padding-bottom: 8px; }}
        .card {{ background: white; border-radius: 8px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 20px 0; }}
        .stat-box {{ background: #f5f5f5; padding: 15px; border-radius: 8px; text-align: center; }}
        .stat-value {{ font-size: 24px; font-weight: bold; color: #667eea; }}
        .stat-label {{ font-size: 12px; color: #666; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background: #f5f5f5; font-weight: 600; }}
        tr:nth-child(even) {{ background: #f9f9f9; }}
        .highlight {{ background: #e8f4fd; font-weight: 600; }}
        #chart1, #chart2, #chart3 {{ width: 100%; display: flex; justify-content: center; }}
    </style>
</head>
<body>
    <h1>MoA-Evo-T2S 效果评估结果</h1>
    <p style="color: #666;">对比基线: Direct / MoA / Trace2Skill-S / MoA-Evo-T2S</p>

    <div class="card">
        <h2>评估汇总</h2>
        <table>
            <tr>
                <th>方法</th>
                <th>成功率</th>
                <th>Token消耗</th>
                <th>Patches</th>
                <th>Avg置信度</th>
                <th>Skill Graph</th>
            </tr>
"""

    for m in methods:
        r = results[m]
        html += f"""
            <tr class="{'highlight' if m == 'MoA-Evo-T2S' else ''}">
                <td><strong>{m}</strong></td>
                <td>{r.success_count}/{r.total_tasks} ({100*r.success_count/r.total_tasks:.1f}%)</td>
                <td>{r.total_tokens:,}</td>
                <td>{r.total_patches}</td>
                <td>{r.avg_confidence:.2f}</td>
                <td>{r.skill_graph_nodes} nodes, {r.skill_graph_edges} edges</td>
            </tr>
"""

    html += """
        </table>
    </div>

    <div class="card">
        <h2>成功率对比</h2>
        <div id="chart1"></div>
    </div>

    <div class="card">
        <h2>Token消耗对比</h2>
        <div id="chart2"></div>
    </div>

    <div class="card">
        <h2>Patches & Skill Graph</h2>
        <div id="chart3"></div>
    </div>

    <script>
    const data = """ + json.dumps(patch_data) + """;

    const chart1 = Plot.plot({
        width: 600, height: 300, margin: 40,
        title: "Success Rate Comparison",
        x: {{ label: "Method" }}, y: {{ label: "Success Rate (%)", domain: [0, 100] }},
        marks: [
            Plot.barY(data, {{ x: "method", y: "success_rate", fill: "#667eea" }}),
            Plot.text(data, {{ x: "method", y: "success_rate", text: d => d.success_rate.toFixed(1) + "%", dy: -10 }})
        ]
    });
    document.getElementById('chart1').appendChild(chart1);

    const chart2 = Plot.plot({
        width: 600, height: 300, margin: 40,
        title: "Token Cost Comparison",
        x: {{ label: "Method" }}, y: {{ label: "Total Tokens" }},
        marks: [
            Plot.barY(data, {{ x: "method", y: "tokens", fill: "#f5576c" }}),
            Plot.text(data, {{ x: "method", y: "tokens", text: d => d.tokens.toLocaleString(), dy: -10 }})
        ]
    });
    document.getElementById('chart2').appendChild(chart2);

    const chart3 = Plot.plot({
        width: 600, height: 300, margin: 40,
        title: "Patches & Skill Graph",
        x: {{ label: "Method" }}, y: {{ label: "Count" }},
        marks: [
            Plot.barY(data, {{ x: "method", y: "patches", fill: "#4CAF50", label: "Patches" }}),
            Plot.barY(data, {{ x: "method", y: "skill_graph_nodes", fill: "#00bcd4", label: "Nodes" }})
        ]
    });
    document.getElementById('chart3').appendChild(chart3);
    </script>
</body>
</html>"""

    with open(output_path, 'w') as f:
        f.write(html)

    print(f"\nVisualization saved to: {output_path}")


if __name__ == "__main__":
    # 加载任务: 3 domains x 3 tasks
    print("Loading tasks from ClawBench...")
    loader = ClawBenchLoader(domain="code-assistance", max_tasks_per_domain=3)
    tasks = []
    for domain in ["code-assistance", "debugging", "calendar"]:
        loader = ClawBenchLoader(domain=domain, max_tasks_per_domain=3)
        tasks.extend(loader.load_tasks())

    print(f"Loaded {len(tasks)} tasks from 3 domains")

    # 运行评估
    results = run_evaluation(tasks, methods=["Direct", "MoA", "MoA-Evo-T2S"])

    # 保存结果
    output_dir = "assets/output/evaluation"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存JSON
    results_json = {
        method: {
            "success_rate": 100 * r.success_count / r.total_tasks,
            "total_tasks": r.total_tasks,
            "success_count": r.success_count,
            "failed_count": r.failed_count,
            "total_tokens": r.total_tokens,
            "total_patches": r.total_patches,
            "avg_confidence": r.avg_confidence,
            "skill_graph_nodes": r.skill_graph_nodes,
            "skill_graph_edges": r.skill_graph_edges,
        }
        for method, r in results.items()
    }
    with open(f"{output_dir}/results_{timestamp}.json", 'w') as f:
        json.dump(results_json, f, indent=2)

    # 生成可视化
    generate_visualization(results, f"{output_dir}/visualization_{timestamp}.html")

    print(f"\nResults saved to: {output_dir}/")
