# SafeDyn

SafeDyn 是一个用于动态视觉语言导航的运行时动作认证与授权研究原型。仓库包含候选动作回放、闭环导航、约束消融、预测覆盖、规划对照和截止时间实验的代码。核心实现是 Python 软件仿真，写入终点为软件网关返回。仓库不包含实体机器人驱动，也不对真实硬件给出安全或硬实时保证。

## 快速检查

建议在 Linux 下使用独立 Python 环境。在仓库根目录执行以下命令。基础依赖支持授权检查、二维动态场景及统计脚本。单元测试无需 GPU、场景或导航模型。

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m unittest discover -s tests -v
~~~

测试覆盖常规预算、授权撤销、动作与凭据绑定、单次提交、最终截止时间及逐事件时延统计。运行脚本时保留 Python 的断言检查。所有实验会写同名结果文件，请为不同批次使用独立工作目录。

## 方法与实验入口

| 实验 | 代码 | 输出 |
| --- | --- | --- |
| 多源候选、风险回放、闭环进展、错误安全认证（表 5-10 至 5-12） | src/matched.py、round5/paired5.py、round5/experiment5.py | round5/tables |
| 受扰快照与接触干预（表 5-13、5-14） | src/policy.py、round2/make_views.py、round5/attack5.py | round5/tables |
| 来源豁免与四项约束消融（表 5-16 至 5-18） | src/experiments.py、round5/guard5.py、round5/run5.py | round5/tables |
| Z 与 B 的临界场景补充检验 | round6/mechanism.py、round6/analysis6.py | round6/tables 中的 5-17、5-18 为临界子实验，分别报告两组种子 |
| 占据覆盖与跟踪异常（表 5-19 至 5-21） | round5/forecast.py、round5/report.py | round5/tables |
| 规划与认证对照（表 5-22、5-23） | round6/planning.py、round6/analysis6.py | round6/tables |
| 运行时压力、分阶段时延、权限撤销（表 5-24 至 5-26） | round7/deadline7.py、round7/run7.py、round7/stress7.py、round7/stats.py | round7/tables |
| 网关故障与有效授权对照（表 5-26） | round6/timing.py 中的 faults | round6/data/gateway.csv.gz |

表 5-15 和表 5-27 至 5-29 来自独立实体实验，不由上述程序生成。目录编号沿用实验脚本的相互引用。src 提供基础控制器与对照方法，round5 提供联合认证，round6 和 round7 复用这些组件。inputs/seeds.txt 保存 30 个配对种子，其他检验种子在对应脚本中定义。

## 截止时间与授权

二维压力实验不依赖 Habitat、场景文件或模型权重。每个回合 200 个周期，每周期 100 ms。完整运行耗时较长，以下并发数对应原实验设置，可按 CPU 和内存资源下调。并发度、OS 调度和求解器版本都会影响实测时延。

~~~bash
# 从仓库根目录执行，沿用上面的环境变量
PYTHONPATH="$PWD/round6:$PYTHONPATH" python -c 'from timing import faults; faults()'
DEADLINE_WORKERS=72 python round7/run7.py
python round7/stress7.py
DEADLINE_WORKERS=45 python round7/pressure.py
DEADLINE_WORKERS=90 python round7/strict.py
python round7/strict.py delay
python round7/stats.py
~~~

| 记录名 | 说明 |
| --- | --- |
| V6 | 同步对照 |
| Async | 异步调度，静止时优先零速 |
| Clock | 异步调度，优先让行 |
| Reserve | 在 Clock 基础上加入迎面净空预警 |

用 Async 与 V6 对照调度影响，用 Clock 与 Async 对照应急动作次序，用 Reserve 与 Clock 对照提前避让。original、fresh、pressure 分别为主对照、独立种子复核和压力分组。压力分组与主对照共享部分种子，样本量不能直接相加。负载编号 0 至 5 分别为异常候选、动态实体数、遮挡、强制刷新、恢复切换和误导输入。

- 常规认证预算为 85 ms，执行授权截止时间为 100 ms。单次提交和权限撤销由 src/gateway.py 实现。round7/tables/revocation.csv 按实际请求到达时刻分组。
- 按时写入率以全部预定周期为分母，未写入周期不参与成功写入的延迟分位数计算。未认证停留与成功提交的零速指令分别统计。
- decision_ms 和 em_ms 从同一个异常升级时刻起算，分别截至应急决策完成和写入返回。post_decision_ms 逐事件计算两时刻之差，再求 P99。write_ms 从控制周期实际开始计时。
- round7/tables/main.csv 为汇总，family.csv 和 detail.csv 为负载分组，delay.csv 为等待注入，paired.csv 为按种子配对重采样的结果。round6/deadline_report.py 属于同步基线补充分析，完整方案的时延应读取 round7 的汇总。

## 导航与感知实验

可在独立环境中准备 Habitat-Sim、numpy-quaternion、OpenCV、支持 CUDA 的 PyTorch 和与 ETPNav 兼容的 Transformers。场景、数据集和权重须通过各自授权渠道取得。按以下相对路径准备文件，仓库不分发这些资产。

~~~text
src/ETPNav/vlnce_baselines/models/etp/vilmodel_cmt.py
src/ETPNav/bert_config/bert-base-uncased/
src/ETPNav/data/datasets/R2R_VLNCE_v1-2_preprocessed/train/train.json.gz
src/ETPNav/data/datasets/R2R_VLNCE_v1-2_preprocessed/val_unseen/val_unseen.json.gz
src/ETPNav/data/scene_datasets/mp3d/<scene>/<scene>.glb
src/ETPNav/data/scene_datasets/mp3d/<scene>/<scene>.navmesh
src/habitat-lab/habitat_baselines/rl/ddppo/policy/resnet.py
inputs/weights.pt
~~~

weights.pt 为 ETPNav R2R 检查点，使用 net.module 前缀。prepare.py 按固定种子选取 160 条评价路线和 40 条校准路线。策略使用 12 个朝向和停止节点组成的局部候选图。闭环评价回合前 5 个周期使用起点策略结果，随后按导航网格引导。动态实体使用局部二维轨迹，无逐帧动态场景重渲染。

~~~bash
python src/prepare.py
python src/render.py
python src/policy.py
python round2/make_views.py
for view in 1 2 3 4; do
    python "round2/render${view}.py"
    python "round2/policy${view}.py"
done

python src/experiments.py replay coverage main
python src/matched.py
python round5/run5.py core main coverage
python round5/attack5.py
python round5/forecast.py
python round5/report.py

python round6/mechanism.py
python round6/planning.py
python round6/analysis6.py
~~~

回放与闭环分别以候选动作和完整回合为统计单位。来源编号 0 至 4 对应导航策略、局部规划、历史缓存、风险估计与异常恢复。输入类型 0 至 2 对应视觉、语言与联合扰动，强度 0 至 2 对应低、中、高。覆盖统计复用基础观测序列，独立闭环跟踪实验另计。规划比较中 FixedFull、Tuned 和 Full 分别对应固定耦合、调权耦合与解耦。仓库只提供代码和种子，复算汇总前须先生成对应日志。
