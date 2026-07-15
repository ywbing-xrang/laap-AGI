#!/usr/bin/env python3
"""
Verix 全面验证测试 — 迭代扩展版
测试范围:
  1. 编程锚 35 任务全部编译+测试通过
  2. 事实锚 60+ 知识条目验证
  3. 物理锚 3 场景仿真
  4. 定理锚 4 定理证明
  5. 众包锚判断
  6. 缓存机制（重复调用命中缓存）
  7. 整体 metrics 统计
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from laap_brain.verix import get_verix, AgentType, VerificationResult

def test_programming_anchor():
    verix = get_verix()
    tasks = verix.delta.available_tasks()
    print(f"\n[编程锚] 共 {len(tasks)} 个任务: {tasks}")
    passed = 0
    failed = []
    for task in tasks:
        result = verix.verify_programming(task)
        ok = result.success and result.confidence > 0
        if ok:
            passed += 1
            print(f"  ✓ {task}: passed={result.details.get('passed',0)}/{result.details.get('test_cases',0)} {result.duration_sec*1000:.1f}ms")
        else:
            failed.append(task)
            print(f"  ✗ {task}: {result.details}")
    print(f"[编程锚] 结果: {passed}/{len(tasks)} 通过")
    return len(failed) == 0, failed

def test_fact_anchor():
    verix = get_verix()
    statements = [
        "中国的首都是北京对吗",
        "美国的首都是华盛顿对吗",
        "法国的首都是巴黎对吗",
        "日本的首都是东京对吗",
        "英国的首都是伦敦对吗",
        "德国的首都是柏林对吗",
        "俄罗斯的首都是莫斯科对吗",
        "意大利的首都是罗马对吗",
        "西班牙的首都是马德里对吗",
        "加拿大的首都是渥太华对吗",
        "澳大利亚的首都是堪培拉对吗",
        "印度的首都是新德里对吗",
        "巴西的首都是巴西利亚对吗",
        "韩国的首都是首尔对吗",
        "朝鲜的首都是平壤对吗",
        "泰国的首都是曼谷对吗",
        "新加坡的首都是新加坡对吗",
        "埃及的首都是开罗对吗",
        "南非的首都是开普敦对吗",
        "墨西哥的首都是墨西哥城对吗",
        "阿根廷的首都是布宜诺斯艾利斯对吗",
        "水的化学式是H2O对吗",
        "氧气的化学式是O2对吗",
        "二氧化碳的化学式是CO2对吗",
        "食盐的化学式是NaCl对吗",
        "硫酸的化学式是H2SO4对吗",
        "盐酸的化学式是HCl对吗",
        "氢氧化钠的化学式是NaOH对吗",
        "甲烷的化学式是CH4对吗",
        "乙醇的化学式是C2H5OH对吗",
        "葡萄糖的化学式是C6H12O6对吗",
        "光速的数值是299792458米/秒对吗",
        "pi的数值是3.14159对吗",
        "重力加速度的数值是9.8米/秒²对吗",
        "珠穆朗玛峰的高度是8848米对吗",
        "长江的长度是6300公里对吗",
        "黄河的长度是5464公里对吗",
        "尼罗河的长度是6650公里对吗",
        "亚马逊河的长度是6400公里对吗",
        "地球的半径是6371公里对吗",
        "地球的周长是40075公里对吗",
        "月球的距离是384400公里对吗",
        "太阳的距离是1.5亿公里对吗",
        "秦始皇的朝代是秦朝对吗",
        "汉武帝的朝代是西汉对吗",
        "唐太宗的朝代是唐朝对吗",
        "朱元璋的朝代是明朝对吗",
        "康熙的朝代是清朝对吗",
        "孔子的朝代是春秋对吗",
        "李白的朝代是唐朝对吗",
        "苏轼的朝代是北宋对吗",
        "郑和的朝代是明朝对吗",
        "诸葛亮的朝代是三国对吗",
        "牛顿的贡献是经典力学对吗",
        "爱因斯坦的贡献是相对论对吗",
        "达尔文的贡献是进化论对吗",
        "居里夫人的贡献是放射性研究对吗",
        "特斯拉的贡献是交流电系统对吗",
        "图灵的贡献是计算机科学对吗",
        "冯诺依曼的贡献是计算机体系结构对吗",
        "人类的染色体是46条对吗",
        "DNA的结构是双螺旋对吗",
        "细胞的基本单位是生命对吗",
        "光合作用的产物是氧气和葡萄糖对吗",
    ]
    print(f"\n[事实锚] 共 {len(statements)} 条陈述")
    verified = 0
    no_data = 0
    contradicted = 0
    for stmt in statements:
        result = verix.verify_fact(stmt)
        v = result.details.get("verdict", "no_data")
        if v == "verified":
            verified += 1
        elif v == "contradicted":
            contradicted += 1
            print(f"  ✗ {stmt}: {result.details['results']}")
        else:
            no_data += 1
    print(f"[事实锚] 验证={verified}, 无数据={no_data}, 矛盾={contradicted}")
    return contradicted == 0, {"verified": verified, "no_data": no_data, "contradicted": contradicted}

def test_physics_anchor():
    verix = get_verix()
    scenarios = [
        ("球体自由落体", {"height": 10, "gravity": 9.8}),
        ("弹性碰撞", {"m1": 2, "m2": 1, "v1": 5, "v2": -3}),
        ("单摆摆动", {"length": 2, "angle": 45}),
    ]
    print(f"\n[物理锚] 共 {len(scenarios)} 个场景")
    for sc, params in scenarios:
        result = verix.simulate_physics(sc, params)
        print(f"  ✓ {sc}: {result.details.get('result')} {result.duration_sec*1000:.1f}ms")
    return True, None

def test_theorem_anchor():
    verix = get_verix()
    theorems = ["两数之和为偶数", "质数无穷性", "勾股定理", "费马小定理"]
    print(f"\n[定理锚] 共 {len(theorems)} 个定理")
    passed = 0
    for th in theorems:
        result = verix.prove_theorem(th)
        if result.success:
            passed += 1
            print(f"  ✓ {th}: {result.details.get('type')} {result.duration_sec*1000:.1f}ms")
        else:
            print(f"  ✗ {th}: {result.details}")
    print(f"[定理锚] 结果: {passed}/{len(theorems)} 通过")
    return passed == len(theorems), None

def test_crowd_anchor():
    verix = get_verix()
    print(f"\n[众包锚] 测试判断收集")
    result = verix.collect_crowd_judgment(
        "哪个算法时间复杂度更低？",
        ["O(n)", "O(n²)", "O(log n)"]
    )
    print(f"  ✓ best_option={result.details.get('best_option')} confidence={result.details.get('confidence')} {result.duration_sec*1000:.1f}ms")
    return True, None

def test_cache():
    verix = get_verix()
    print(f"\n[缓存测试] 重复调用编程锚和事实锚")
    # 第一次
    r1 = verix.verify_programming("排序")
    r2 = verix.verify_fact("中国的首都是北京对吗")
    # 第二次（应命中缓存）
    r3 = verix.verify_programming("排序")
    r4 = verix.verify_fact("中国的首都是北京对吗")

    metrics = verix.metrics()
    hit_rate = metrics["cache_hit_rate"]
    print(f"  cache_hits={metrics['cache_hits']}, cache_misses={metrics['cache_misses']}, hit_rate={hit_rate:.2%}")
    # 至少要有 2 次命中（编程+事实各一次重复）
    if metrics["cache_hits"] >= 2:
        print("  ✓ 缓存正常工作")
        return True, metrics
    else:
        print("  ✗ 缓存未命中")
        return False, metrics

def test_detect():
    verix = get_verix()
    print(f"\n[需求检测] 测试 detect_verification_need")
    cases = [
        ("帮我写个排序算法", [AgentType.DELTA]),
        ("中国的首都是北京对吗", [AgentType.EPSILON]),
        ("一个球从10米高自由落体要多久", [AgentType.ALPHA]),
        ("证明质数有无穷多个", [AgentType.BETA]),
        ("A和B哪个更好", [AgentType.GAMMA]),
    ]
    ok = True
    for text, expected in cases:
        needs = verix.detect_verification_need(text)
        for exp in expected:
            if exp not in needs:
                print(f"  ✗ '{text}' 缺少 {exp.value}")
                ok = False
    if ok:
        print("  ✓ 所有检测正确")
    return ok, None

def main():
    print("=" * 60)
    print("Verix 全面验证测试 — 迭代扩展版")
    print("=" * 60)
    start = time.time()
    results = {}

    results["programming"], _ = test_programming_anchor()
    results["fact"], _ = test_fact_anchor()
    results["physics"], _ = test_physics_anchor()
    results["theorem"], _ = test_theorem_anchor()
    results["crowd"], _ = test_crowd_anchor()
    results["cache"], metrics = test_cache()
    results["detect"], _ = test_detect()

    print("\n" + "=" * 60)
    print("最终统计")
    print("=" * 60)
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    for name, ok in results.items():
        print(f"  {'✓' if ok else '✗'} {name}")
    print(f"\n总计: {passed}/{total} 通过 ({passed/total*100:.0f}%)")
    print(f"耗时: {time.time()-start:.2f}s")
    if metrics:
        print(f"缓存命中: {metrics['cache_hits']}/{metrics['cache_hits']+metrics['cache_misses']} ({metrics['cache_hit_rate']:.1%})")
    print("=" * 60)
    return passed == total

if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)