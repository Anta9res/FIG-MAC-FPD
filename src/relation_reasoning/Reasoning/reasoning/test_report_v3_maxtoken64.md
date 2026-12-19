# max_tokens=64 参数测试报告

## 测试配置

### 参数变更
- **max_tokens**: 128 → **64** （减少50%）
- **gpu_memory_utilization**: 0.85 → **0.95** （提高12%）
- 其他参数保持不变

### 测试目的
验证降低max_tokens是否能够：
1. 提升推理速度
2. 保持输出质量
3. 无截断问题

## 测试结果

### 核心指标对比

| 指标 | max_tokens=128 | max_tokens=64 | 差异 |
|------|----------------|---------------|------|
| **成功率** | 100% (20/20) | 100% (20/20) | ✅ 相同 |
| **推理速度** | 9.11 samples/s | 9.38 samples/s | ✅ +3% |
| **推理耗时** | 2.19秒 | 2.13秒 | ✅ -0.06秒 |
| **GPU利用率** | 0.85 | 0.95 | +0.10 |

### Reasoning长度对比

| 统计项 | max_tokens=128 | max_tokens=64 | 差异 |
|--------|----------------|---------------|------|
| **平均长度** | 295 字符 | 288 字符 | -7 字符 |
| **最小长度** | 187 字符 | 252 字符 | +65 字符 |
| **最大长度** | 391 字符 | 367 字符 | -24 字符 |

### 输出一致性分析

- **完全相同**: 13/20 (65%) ✅
- **存在差异**: 7/20 (35%) ⚠️

## 问题发现

### ⚠️ 截断问题

发现**至少1个样本明显被截断**：

**样本22** (global_index: 22):
- **max_tokens=128** (390字符，完整):
  > "The cross-lingual and cross-figurative generalization framework in Paper B, which trains on one language or figure of speech and tests on others, can inspire Paper A by providing a method to evaluate the transferability of multilingual models' knowledge across languages and linguistic phenomena, addressing the problem of distinguishing between superficial patterns and true cross-lingual knowledge"

- **max_tokens=64** (367字符，**被截断**):
  > "The cross-lingual and cross-figurative generalization framework in Paper B, which trains on one language or figure of speech and tests on others, can inspire Paper A by demonstrating how multilingual models can learn transferable representations that generalize across languages and tasks, thereby addressing the problem of evaluating cross-ling"

**截断位置**: "...evaluating cross-ling" - 明显句子未完成

### 差异样本统计

7个存在差异的样本中：
- **明确截断**: 至少1个（样本22）
- **可能重新表述**: 6个（由于temperature=0，理论上应该确定性，但仍有差异）

### 差异原因分析

1. **Token限制导致截断** ⚠️
   - max_tokens=64时，部分reasoning生成未完成就被截断
   - 影响输出质量和可读性

2. **非确定性差异** ⚠️
   - 即使temperature=0，仍有7/20样本产生不同输出
   - 可能原因：
     - 不同的max_tokens影响了采样过程
     - GPU内存利用率变化影响了计算精度
     - vLLM引擎的内部状态差异

## 全量推理时间预估

| 参数配置 | 推理速度 | 预计总耗时 | 节省时间 |
|----------|----------|------------|----------|
| max_tokens=128, gpu=0.85 | 9.11 samples/s | **16.5 小时** | - |
| max_tokens=64, gpu=0.95 | 9.38 samples/s | **16.0 小时** | 0.5 小时 |

**时间节省**: 仅**0.5小时** (3%)

## 质量风险评估

### 高风险 ⚠️

1. **输出截断**:
   - 5%的样本（1/20）明显被截断
   - 全量推理可能影响27,000个样本（540,005 × 5%）
   - 截断的reasoning不完整，失去可读性

2. **输出不一致**:
   - 35%的样本（7/20）产生不同输出
   - 即使temperature=0也不确定
   - 可能影响189,000个样本（540,005 × 35%）

3. **时间收益低**:
   - 仅节省0.5小时（3%）
   - 风险/收益比不合理

## 结论与建议

### ❌ 不建议使用max_tokens=64

**原因**:
1. **存在明确的截断问题**（至少1/20样本）
2. **输出不一致率高**（7/20样本，35%）
3. **时间节省微小**（仅0.5小时，3%）
4. **质量风险高**（可能影响20万+样本）

### ✅ 建议使用max_tokens=128

**原因**:
1. ✅ 无明显截断问题
2. ✅ 输出质量高
3. ✅ 100%成功率
4. ✅ 推理时间可接受（16.5小时）
5. ✅ 质量风险低

### 备选方案

如果需要提升速度，建议：
1. **保持max_tokens=128**
2. **仅提高gpu_memory_utilization至0.95**
3. 预期效果：
   - 推理速度可能提升至~9.3 samples/s
   - 预计总耗时降至~16.2小时
   - 质量风险低

## 测试文件

### 输出文件
- ✅ `/path/to/data/data/reasoning_project/test_results_20_v3_maxtoken64/reasoning_results.csv`
- ✅ `/path/to/data/data/reasoning_project/test_results_20_v3_maxtoken64/reasoning_results_full.json`
- ✅ `/path/to/data/data/reasoning_project/test_results_20_v3_maxtoken64/inference_summary.json`

---

**测试时间**: 2025-11-11 16:43  
**测试人**: 执行者 Cascade  
**结论**: ❌ **不建议采用max_tokens=64** - 存在截断风险，质量收益比不合理
**建议**: ✅ **使用max_tokens=128, gpu_memory_utilization=0.95**
