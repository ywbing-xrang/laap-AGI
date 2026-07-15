#!/usr/bin/env python3
"""
LAAP 端到端集成测试
====================
验证链路: API -> AGIAgent -> Verix -> 自然语言回复
"""
import sys, os, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from laap.agi.core import create_agi_agent
from laap_brain.api import process_with_laap, get_agi_agent

def test_agi_agent_with_verix():
    """测试 AGIAgent 集成 Verix 并生成回复。"""
    print("\n[Test 1] AGIAgent + Verix 集成")
    with tempfile.TemporaryDirectory() as tmpdir:
        agent = create_agi_agent("TestAris", state_dir=tmpdir)
        assert agent.verix is not None, "Verix 未成功初始化"
        print(f"  ✓ AGIAgent 初始化成功，模块数: {agent._module_count()}")

        # 测试编程任务
        result = agent.process_interaction("帮我写个排序算法", domain="code")
        response = result.get("response", "")
        assert response, "未生成回复"
        assert "排序" in response or "编程" in response or "测试" in response, f"回复未包含编程相关内容: {response[:100]}"
        print(f"  ✓ 编程任务回复生成成功 ({result['processing_time_ms']}ms)")

        # 测试事实验证
        result = agent.process_interaction("中国的首都是北京对吗", domain="fact")
        response = result.get("response", "")
        assert response, "未生成回复"
        assert "✅" in response or "事实" in response or "正确" in response, f"回复未包含验证结论: {response[:100]}"
        print(f"  ✓ 事实验证回复生成成功 ({result['processing_time_ms']}ms)")

        # 测试普通对话
        result = agent.process_interaction("你好", domain="general")
        response = result.get("response", "")
        assert response, "未生成回复"
        assert "你好" in response or "Aris" in response or "认知" in response, f"回复异常: {response[:100]}"
        print(f"  ✓ 普通对话回复生成成功 ({result['processing_time_ms']}ms)")

def test_api_calls_agi_agent():
    """测试 API 入口优先调用 AGIAgent。"""
    print("\n[Test 2] API -> AGIAgent 链路")

    # 编程任务
    result = process_with_laap([{"role": "user", "content": "帮我写个爬楼梯算法"}])
    assert result.get("engine", "").startswith("laap-agi"), f"引擎应为 laap-agi，实际: {result.get('engine')}"
    assert result.get("content", ""), "API 未返回内容"
    print(f"  ✓ API 编程任务 -> {result['engine']}")

    # 事实任务
    result = process_with_laap([{"role": "user", "content": "水的化学式是H2O对吗"}])
    assert result.get("engine", "").startswith("laap-agi"), f"引擎应为 laap-agi，实际: {result.get('engine')}"
    print(f"  ✓ API 事实验证 -> {result['engine']}")

    # 普通对话
    result = process_with_laap([{"role": "user", "content": "你现在感觉如何"}])
    assert result.get("engine", "").startswith("laap-agi"), f"引擎应为 laap-agi，实际: {result.get('engine')}"
    print(f"  ✓ API 普通对话 -> {result['engine']}")

def test_verix_cache_hit():
    """测试 Verix 缓存命中。"""
    print("\n[Test 3] Verix 缓存机制")
    agent = get_agi_agent()
    if agent is None:
        print("  ⚠ AGIAgent 未加载，跳过缓存测试")
        return

    # 第一次调用
    r1 = agent.process_interaction("中国的首都是北京对吗", domain="fact")
    t1 = r1["processing_time_ms"]

    # 第二次调用（应命中缓存）
    r2 = agent.process_interaction("中国的首都是北京对吗", domain="fact")
    t2 = r2["processing_time_ms"]

    print(f"  第一次: {t1}ms, 第二次: {t2}ms")
    if t2 < t1:
        print(f"  ✓ 第二次明显更快，缓存生效")
    else:
        print(f"  ⚠ 第二次未明显更快（可能缓存未命中或测试波动）")

def test_cognitive_state_in_response():
    """测试认知状态被正确注入。"""
    print("\n[Test 4] 认知状态完整性")
    agent = get_agi_agent()
    if agent is None:
        print("  ⚠ AGIAgent 未加载，跳过")
        return

    result = agent.process_interaction("帮我写个GCD函数", domain="code")
    assert "conscious" in result or "cognitive_state" in result, "缺少认知状态"
    assert "response" in result, "缺少回复字段"
    verix = result.get("verix", [])
    delta_found = any(v.get("agent") == "delta" for v in verix)
    assert delta_found, "Verix 编程锚未触发"
    print(f"  ✓ 认知状态完整，Verix delta 触发: {delta_found}")

def main():
    print("=" * 60)
    print("LAAP 端到端集成测试")
    print("=" * 60)
    start = time.time()

    try:
        test_agi_agent_with_verix()
    except Exception as e:
        print(f"  ✗ Test 1 失败: {e}")

    try:
        test_api_calls_agi_agent()
    except Exception as e:
        print(f"  ✗ Test 2 失败: {e}")

    try:
        test_verix_cache_hit()
    except Exception as e:
        print(f"  ✗ Test 3 失败: {e}")

    try:
        test_cognitive_state_in_response()
    except Exception as e:
        print(f"  ✗ Test 4 失败: {e}")

    print(f"\n{'=' * 60}")
    print(f"总耗时: {time.time() - start:.2f}s")
    print("=" * 60)

if __name__ == "__main__":
    main()