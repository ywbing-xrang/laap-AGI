#!/usr/bin/env python3
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aris_brain.aris_rules_engine import RulesEngine

engine = RulesEngine()

tests = [
    ("帮我写个爬楼梯算法", "task", "爬楼梯"),
    ("实现一个最大子数组和", "task", "最大子数组和"),
    ("零钱兑换问题怎么解", "task", "零钱兑换"),
    ("求GCD的代码", "task", "GCD"),
    ("两个列表求交集", "task", "交集"),
    ("旋转数组怎么实现", "task", "旋转数组"),
    ("秦始皇的朝代是秦朝对吗", "statement", "秦始皇的朝代是秦朝"),
    ("光速的数值是299792458米/秒对吗", "statement", "光速的数值是299792458米/秒"),
    ("DNA的结构是双螺旋对吗", "statement", "DNA的结构是双螺旋"),
]

print("规则引擎 extract_intent 测试")
print("=" * 50)
ok = 0
for text, key, expected_sub in tests:
    intent = engine.extract_intent(text)
    val = intent.get("params", {}).get(key, "")
    pass_ = expected_sub in val or val == expected_sub
    if pass_:
        ok += 1
        print(f"  ✓ '{text[:20]}...' -> {key}={val}")
    else:
        print(f"  ✗ '{text[:20]}...' -> {key}={val} (期望包含 {expected_sub})")

print(f"\n结果: {ok}/{len(tests)} 通过")

# 测试规则匹配
print("\n规则匹配测试")
print("=" * 50)
rule_tests = [
    "帮我写个旋转数组的代码",
    "中国的首都是北京对吗",
    "证明勾股定理",
]
for text in rule_tests:
    match = engine.match(text)
    if match:
        rule, score = match
        print(f"  ✓ '{text[:20]}...' -> {rule.name} (score={score:.2f})")
    else:
        print(f"  ✗ '{text[:20]}...' -> 无匹配")