"""Print a before/after comparison table from out/summary-*.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
b = json.load(open(os.path.join(HERE, "out", "summary-before.json")))
a = json.load(open(os.path.join(HERE, "out", "summary-after.json")))
rows = [("avg_score", "平均得分"), ("avg_latency_s", "平均耗时(秒)"), ("avg_input_tokens", "平均输入 token"),
        ("avg_output_tokens", "平均输出 token"), ("avg_model_calls", "模型调用次数"), ("avg_tool_calls", "工具调用次数")]
print("| 指标 | 修复前 v1 | 修复后 v2 |")
print("|---|---|---|")
for k, label in rows:
    print(f"| {label} ({k}) | {b[k]} | {a[k]} |")
print(f"| 未通过的检查 | {', '.join(b['failed_checks']) or '-'} | {', '.join(a['failed_checks']) or '-'} |")
print(f"| 追踪模式 | {b['tracing_mode']} | {a['tracing_mode']} |")
