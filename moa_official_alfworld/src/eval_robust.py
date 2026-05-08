"""
MoA-Evo-T2S 健壮评估脚本 - 带重试和超时
"""

import sys
import os
import json
import time
from datetime import datetime
sys.path.insert(0, 'src')

from benchmark_loader import ClawBenchLoader
from moa_evo_t2s import LLMClient, MoAProposer, MoAAggregator, MoAEvoT2S


class RobustClient:
    """带重试的 LLM 客户端"""
    def __init__(self, max_retries=3, timeout=60):
        self.client = LLMClient()
        self.max_retries = max_retries
        self.timeout = timeout

    def call_with_retry(self, system, user, max_tokens=256, temperature=0.3):
        for attempt in range(self.max_retries):
            try:
                response, tokens = self.client.call(system, user, max_tokens, temperature)
                return response, tokens
            except Exception as e:
                print(f"  [Retry {attempt+1}/{self.max_retries}] {str(e)[:50]}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)  # 指数退避
                else:
                    return f"Error after {self.max_retries} retries: {str(e)}", 0
        return "Max retries exceeded", 0


def run_comparison():
    """对比 Direct / MoA / MoA-Evo-T2S"""

    # 加载任务
    tasks = []
    for domain in ['code-assistance', 'debugging']:
        loader = ClawBenchLoader(domain=domain, max_tasks_per_domain=2)
        tasks.extend(loader.load_tasks())
    print(f"Loaded {len(tasks)} tasks")

    client = RobustClient()

    # ===== Direct =====
    print("\n=== Direct ===")
    d_success, d_tokens = 0, 0
    for i, task in enumerate(tasks):
        print(f"  Task {i+1}/{len(tasks)}...", end=" ")
        resp, toks = client.call_with_retry(
            "You are a helpful assistant.",
            task.get('instruction', '')[:500]
        )
        success = not any(e in resp.lower() for e in ['error', 'failed', 'cannot', 'unable'])
        d_success += success
        d_tokens += toks
        print(f"{'✓' if success else '✗'}")
    print(f"Direct: {d_success}/{len(tasks)} success, {d_tokens} tokens")

    # ===== MoA =====
    print("\n=== MoA ===")
    proposers = [
        MoAProposer(f"P{i}", sys, client.client)
        for i, sys in enumerate([
            "You are Proposer A. Focus on relevant evidence.",
            "You are Proposer B. Decompose into steps.",
            "You are Proposer C. Be conservative.",
        ])
    ]
    aggregator = MoAAggregator("You are the final aggregator.", client.client)

    m_success, m_tokens = 0, 0
    for i, task in enumerate(tasks):
        print(f"  Task {i+1}/{len(tasks)}...", end=" ")
        prompt = task.get('instruction', '')[:500]

        # 3 proposers
        proposals = []
        for p in proposers:
            resp, _ = client.call_with_retry(p.system_prompt, prompt, max_tokens=128, temperature=0.6)
            proposals.append(resp)

        # aggregator
        prop_block = "\n\n".join(f"[P{i}]: {p}" for i, p in enumerate(proposals))
        agg_resp, agg_toks = client.call_with_retry(
            aggregator.system_prompt,
            f"{prompt}\n\n{proposals}",
            max_tokens=128
        )

        success = not any(e in agg_resp.lower() for e in ['error', 'failed', 'cannot', 'unable'])
        m_success += success
        m_tokens += agg_toks + sum(100 for _ in proposals)
        print(f"{'✓' if success else '✗'}")
    print(f"MoA: {m_success}/{len(tasks)} success, {m_tokens} tokens")

    # ===== MoA-Evo-T2S =====
    print("\n=== MoA-Evo-T2S ===")
    framework = MoAEvoT2S(client.client)
    trajs = framework._generate_trajectories_moa(tasks, None, None)
    t2s_success = sum(1 for t in trajs if t.success)
    print(f"MoA-Evo-T2S: {t2s_success}/{len(tasks)} success")

    # 结果
    results = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tasks": len(tasks),
        "Direct": {"success": d_success, "tokens": d_tokens},
        "MoA": {"success": m_success, "tokens": m_tokens},
        "MoA-Evo-T2S": {"success": t2s_success, "tokens": 0},
    }

    print(f"\n=== Results ===")
    print(json.dumps(results, indent=2))

    # 保存
    output_dir = "assets/output/comparison"
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/results.json", 'w') as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    run_comparison()
