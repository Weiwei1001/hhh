# Sirius vs Maximus 运行 SQL 逻辑对比分析

## 概述

本文档详细对比 Sirius 和 Maximus 在运行 SQL 时的核心差异，包括：
1. Query Plan 生成
2. cuDF 算子生成
3. 数据加载安排
4. 算子执行方式
5. Pipeline vs Serial 执行模型

---

## 1. Query Plan 生成

### Sirius

**流程**：
```
SQL → DuckDB Parser → Logical Plan → GPU Physical Plan
```

**实现位置**：
- `src/sirius_extension.cpp`: `SiriusInitPlanExtractor()` - 提取逻辑计划
- `src/plan/gpu_physical_plan_generator.cpp`: `GPUGeneratePhysicalPlan()` - 生成 GPU 物理计划

**特点**：
- 基于 **DuckDB** 的查询优化器
- 复用 DuckDB 的逻辑计划生成
- 转换为自定义的 `GPUPhysicalOperator` 树

**代码示例**：
```cpp
// sirius_extension.cpp:199
unique_ptr<LogicalOperator> query_plan = SiriusInitPlanExtractor(context, *result, *result->conn);
auto gpu_physical_plan = GPUGeneratePhysicalPlan(context, *result->gpu_context, query_plan, *result->conn);
```

### Maximus

**流程**：
```
SQL → Maximus Parser → Logical Plan → Physical Plan (DAG) → Pipelines
```

**实现位置**：
- `src/maximus/sql/parser.cpp`: SQL 解析
- `src/maximus/dag/query_plan.cpp`: DAG 构建和转换
- `src/maximus/frontend/query_plan_api.cpp`: 查询计划 API

**特点**：
- **自定义查询优化器**
- 使用 **DAG (Directed Acyclic Graph)** 表示查询计划
- 支持算子融合 (Operator Fusion)
- 支持多种引擎 (NATIVE, ACERO, CUDF)

**代码示例**：
```cpp
// query_plan.cpp:31
std::vector<std::shared_ptr<Pipeline>> QueryPlan::to_pipelines() {
    // 1. Fusing operators
    if (ctx_->fusing_enabled) {
        this->fuse_deep();
    }
    // 2. Type inference
    this->infer_types_deep();
    // 3. Convert to physical
    this->convert_to_physical_deep();
    // 4. Break DAG into pipelines
    create_pipelines(root, -1, bcast_op_id_to_inner_pipeline);
}
```

### 对比总结

| 特性 | Sirius | Maximus |
|------|--------|---------|
| 优化器 | DuckDB 优化器 | 自定义优化器 |
| 计划表示 | 树结构 | DAG 结构 |
| 算子融合 | ❌ | ✅ |
| 多引擎支持 | ❌ (仅 GPU) | ✅ (CPU/GPU) |

---

## 2. cuDF 算子生成

### Sirius

**cuDF 使用情况**：

1. **直接调用 cuDF**：
   - `cudf_orderby()` - 在 `gpu_physical_top_n.cpp:58`
   - 位置: `src/cuda/cudf/cudf_orderby.cu`

2. **通过表达式执行器**：
   - `cudf::cast()` - 类型转换
   - `cudf::make_column_from_scalar()` - 常量列
   - `cudf::replace_nulls()` - NULL 处理
   - cuDF 函数库 (算术、字符串等)

3. **自定义 CUDA Kernel**：
   - Table Scan
   - Hash Join
   - Group By / Aggregate

**代码示例**：
```cpp
// gpu_physical_top_n.cpp:58
cudf_orderby(order_by_keys, projection_columns, orders.size(), 
             num_projections, order_by_type, num_results);
```

### Maximus

**cuDF 使用情况**：

1. **广泛使用 cuDF 核心算子**：
   - `cudf::groupby()` - Group By
   - `cudf::stable_sort_by_key()` - Order By
   - `cudf::stable_distinct()` - Distinct
   - `cudf::join()` - Hash Join (可能)
   - `cudf::filter()` - Filter
   - `cudf::project()` - Projection

2. **cuDF 聚合函数**：
   - `cudf::make_sum_aggregation()`
   - `cudf::make_mean_aggregation()`
   - `cudf::make_count_aggregation()`
   - 等等

**代码示例**：
```cpp
// group_by_operator.cpp
auto groupby_obj = ::cudf::groupby::groupby(keys_table_view);
std::vector<std::unique_ptr<::cudf::groupby_aggregation>> aggregations;
// ... 添加聚合函数
auto result = groupby_obj.aggregate(aggregations);

// order_by_operator.cpp:91
std::unique_ptr<::cudf::table> result = ::cudf::stable_sort_by_key(
    complete_view, sort_keys, key_orders, null_orders);
```

### 对比总结

| 特性 | Sirius | Maximus |
|------|--------|---------|
| cuDF Group By | ❌ (自定义) | ✅ (直接调用) |
| cuDF Sort | ✅ (cudf_orderby) | ✅ (stable_sort_by_key) |
| cuDF Join | ❌ (自定义) | ✅ (可能使用) |
| cuDF Filter | 部分 (表达式) | ✅ (直接调用) |
| cuDF Project | 部分 (表达式) | ✅ (直接调用) |
| cuDF Aggregate | ❌ (自定义) | ✅ (直接调用) |

**关键差异**：
- **Sirius**: 主要使用自定义 CUDA kernel，只在排序时直接调用 cuDF
- **Maximus**: **广泛使用 cuDF 核心算子**，充分利用 cuDF 的优化实现

---

## 3. 数据加载安排

### Sirius

**加载方式**：
- **预加载到 GPU Cache**: 使用 `GPUBufferManager` 管理 GPU 缓存
- **按需加载**: Table Scan 时从 CPU 加载到 GPU
- **Pinned Memory**: 使用 pinned memory 加速传输
- **Burst 传输**: 64 MB 块，8 个并行 stream

**实现位置**：
- `src/gpu_buffer_manager.cpp`: GPU 缓存管理
- `src/operator/gpu_physical_table_scan.cpp`: 表扫描和数据加载

**特点**：
- 数据缓存在 GPU 上，避免重复传输
- 使用多个 CUDA stream 并行传输
- 支持缓存命中检查

**代码示例**：
```cpp
// gpu_physical_table_scan.cpp:997-1048
// 使用 8 个 stream，64 MB 块大小
cudaMemcpyAsync(..., cuda_streams[num_cuda_memcpy++ % 8]);
```

### Maximus

**加载方式**：
- **按需加载**: 算子执行时按需加载数据
- **Arrow 格式**: 使用 Arrow 格式存储和传输
- **Batch 处理**: 使用 TableBatch 进行批处理
- **设备感知**: 支持 CPU/GPU 数据存储

**实现位置**：
- `src/maximus/gpu/cudf/table_reader.cpp`: GPU 表读取
- `src/maximus/types/table_batch.cpp`: 批处理
- `src/maximus/operators/gpu/cudf/table_source_operator.cpp`: 表源算子

**特点**：
- 使用 Arrow 格式，与 cuDF 原生兼容
- 支持 streaming 处理（批处理）
- 设备类型可配置（CPU/GPU）

### 对比总结

| 特性 | Sirius | Maximus |
|------|--------|---------|
| 缓存策略 | ✅ GPU Cache | ❌ 按需加载 |
| 数据格式 | 自定义格式 | Arrow 格式 |
| 传输优化 | ✅ Burst (8 streams) | 标准传输 |
| 批处理 | ❌ | ✅ (TableBatch) |
| 设备支持 | GPU only | CPU + GPU |

---

## 4. 算子执行方式

### Sirius

**执行模型**：
- **Pull-based (拉取式)**: Source 算子产生数据，下游算子拉取
- **Pipeline 执行**: 使用 `GPUPipeline` 组织算子
- **串行执行**: 算子级别串行（`ParallelOperator()` 返回 `false`）

**执行流程**：
```cpp
// gpu_executor.cpp:59-184
void GPUExecutor::Execute() {
    for (auto pipeline : scheduled) {
        // 1. Source 产生数据
        pipeline->source->GetData(*source_relation);
        
        // 2. 中间算子串行执行
        for (auto op : pipeline->operators) {
            op->Execute(*prev_relation, *current_relation);
        }
        
        // 3. Sink 收集结果
        if (pipeline->sink) {
            pipeline->sink->Sink(*sink_relation);
        }
    }
}
```

**特点**：
- 算子按顺序执行
- 每个算子等待前一个算子完成
- GPU kernel 内部并行，但算子级别串行

### Maximus

**执行模型**：
- **Push-based (推送式)**: 上游算子推送数据到下游算子
- **Pipeline 执行**: 使用 `Pipeline` 组织算子
- **支持并行**: 使用 Taskflow 支持 pipeline 级别并行

**执行流程**：
```cpp
// pipeline.cpp:134-164
void Pipeline::execute() {
    push(0);  // 从 source 开始推送
}

void Pipeline::push(std::size_t from_op) {
    auto &op = operators_[from_op];
    
    // 产生批次数据
    while (op->has_more_batches(blocking)) {
        auto batch = op->export_next_batch();
        
        // 推送到下游算子
        if (next_op->needs_input(next_port)) {
            next_op->add_input(std::move(batch), next_port);
        }
    }
    
    // 递归推送
    push(from_op + 1);
}
```

**特点**：
- **Push-based**: 数据从上游推送到下游
- **Streaming**: 支持批处理，不需要等待全部数据
- **Pipeline 并行**: 使用 Taskflow 支持多个 pipeline 并行执行

### 对比总结

| 特性 | Sirius | Maximus |
|------|--------|---------|
| 执行模型 | Pull-based | Push-based |
| 算子执行 | 串行 | 串行（但支持 pipeline 并行） |
| 数据流 | 等待完整结果 | Streaming (批处理) |
| Pipeline 并行 | ❌ | ✅ (Taskflow) |
| 内存效率 | 需要完整中间结果 | 流式处理，内存效率更高 |

---

## 5. Pipeline vs Serial

### Sirius

**Pipeline 结构**：
- 使用 `GPUPipeline` 和 `GPUMetaPipeline`
- Pipeline 按顺序执行
- 算子在 pipeline 内串行执行

**执行方式**：
```cpp
// gpu_executor.cpp:66-184
for (int pipeline_idx = 0; pipeline_idx < scheduled.size(); pipeline_idx++) {
    auto pipeline = scheduled[pipeline_idx];
    
    // Pipeline 串行执行
    pipeline->source->GetData(*source_relation);
    
    for (auto op : pipeline->operators) {
        op->Execute(*prev_relation, *current_relation);  // 串行
    }
    
    if (pipeline->sink) {
        pipeline->sink->Sink(*sink_relation);
    }
}
```

**特点**：
- Pipeline 级别：**串行**
- 算子级别：**串行**
- GPU 执行：**并行** (CUDA threads)

### Maximus

**Pipeline 结构**：
- 使用 `Pipeline` 组织算子
- 支持 pipeline 依赖关系
- 使用 Taskflow 支持 pipeline 并行

**执行方式**：
```cpp
// executor.cpp:85-132
void Executor::execute() {
    if (ctx_->n_outer_threads > 1) {
        // Pipeline 级别并行
        for (auto &taskflow : taskflows_) {
            futures.emplace_back(tf_executor_->run(taskflow));
        }
        tf_executor_->wait_for_all();
    } else {
        // Pipeline 串行（但支持依赖调度）
        while (!queue.empty()) {
            auto pipeline_id = queue.front();
            queue.pop();
            pipelines_[pipeline_id]->execute();
            // 调度依赖的 pipeline
        }
    }
}
```

**特点**：
- Pipeline 级别：**支持并行** (Taskflow)
- 算子级别：**串行** (push-based)
- 支持 pipeline 依赖调度

### 对比总结

| 特性 | Sirius | Maximus |
|------|--------|---------|
| Pipeline 并行 | ❌ | ✅ (Taskflow) |
| 算子并行 | ❌ | ❌ |
| 依赖调度 | 简单顺序 | 支持 DAG 依赖 |
| 执行模型 | 完全串行 | Pipeline 并行，算子串行 |

---

## 6. 完整执行流程对比

### Sirius 执行流程

```
1. SQL 解析 (DuckDB)
   ↓
2. 逻辑计划生成 (DuckDB)
   ↓
3. GPU 物理计划生成
   ↓
4. Pipeline 构建
   ↓
5. 执行 Pipeline (串行)
   ├─ Source: GetData() - 从 GPU Cache 或加载数据
   ├─ Operators: Execute() - 串行执行
   │  ├─ Filter: 自定义 kernel
   │  ├─ Projection: 表达式执行器 (部分 cuDF)
   │  ├─ Group By: 自定义 kernel
   │  └─ Top N: cudf_orderby()
   └─ Sink: Sink() - 收集结果
```

### Maximus 执行流程

```
1. SQL 解析 (Maximus Parser)
   ↓
2. 逻辑计划生成 (DAG)
   ↓
3. 算子融合 (可选)
   ↓
4. 类型推断
   ↓
5. 物理计划生成
   ↓
6. Pipeline 构建 (DAG → Pipelines)
   ↓
7. Pipeline 调度 (Taskflow)
   ├─ Pipeline 1 (并行执行)
   │  └─ Push-based 执行
   │     ├─ Source: export_next_batch()
   │     ├─ Filter: cudf::filter()
   │     ├─ Project: cudf::project()
   │     ├─ Group By: cudf::groupby()
   │     └─ Order By: cudf::stable_sort_by_key()
   └─ Pipeline 2 (依赖 Pipeline 1)
```

---

## 7. 关键差异总结

### 架构差异

| 方面 | Sirius | Maximus |
|------|--------|---------|
| **设计理念** | 基于 DuckDB，自定义 GPU 实现 | 模块化，算子级集成 |
| **cuDF 使用** | 最小化（仅排序） | 最大化（核心算子） |
| **执行模型** | Pull-based, 串行 | Push-based, Pipeline 并行 |
| **数据格式** | 自定义 | Arrow (标准) |
| **缓存策略** | GPU Cache | 按需加载 |
| **优化器** | DuckDB | 自定义 |

### 性能影响

**Sirius 优势**：
- GPU Cache 减少数据传输
- 自定义 kernel 可能针对特定场景优化
- 与 DuckDB 深度集成

**Maximus 优势**：
- 充分利用 cuDF 优化实现
- Push-based + Streaming 内存效率更高
- Pipeline 并行提高吞吐量
- 模块化设计，易于扩展

### 适用场景

**Sirius**：
- 需要与 DuckDB 生态系统集成
- 需要 GPU 缓存减少传输开销
- 需要自定义优化特定查询

**Maximus**：
- 需要充分利用 cuDF 性能
- 需要 Pipeline 并行
- 需要模块化和可扩展性
- 需要标准 Arrow 格式兼容

---

## 8. 代码位置参考

### Sirius

- Query Plan: `src/plan/gpu_physical_plan_generator.cpp`
- Executor: `src/gpu_executor.cpp`
- Pipeline: `src/gpu_pipeline.cpp`
- cuDF 调用: `src/operator/gpu_physical_top_n.cpp:58`
- 数据加载: `src/operator/gpu_physical_table_scan.cpp`

### Maximus

- Query Plan: `src/maximus/dag/query_plan.cpp`
- Executor: `src/maximus/exec/executor.cpp`
- Pipeline: `src/maximus/exec/pipeline.cpp`
- cuDF 算子: `src/maximus/operators/gpu/cudf/`
- 数据加载: `src/maximus/gpu/cudf/table_reader.cpp`

---

## 结论

**Sirius** 和 **Maximus** 代表了两种不同的设计理念：

- **Sirius**: 深度集成 DuckDB，最小化 cuDF 依赖，使用自定义实现
- **Maximus**: 模块化设计，最大化 cuDF 使用，Push-based 执行

两者各有优势，选择取决于具体需求和应用场景。

