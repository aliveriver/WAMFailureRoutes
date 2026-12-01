# Physical divergence / co-movement proxy audit

## Design decision

**D — 收口这条事件路线。**

在固定轨迹和预注册规则下，候选间确有目标位姿、接触和末端差异，但可确认的差异几乎都在统一续策略阶段出现，块内确认极少；`eef_object_comovement_proxy` 与最终成败方向仅在 0/62 个混合对中一致。全成功反例也有明显综合差异。因此不把该代理作为当前动作块的选择目标，也不再继续修补“携带/共运动”定义。

## 实测结果

- 固定处理 124 条匿名候选、186 个固定无序候选对；盲标哈希为 `b9300cf69661e1f2e9902e2ba1ae85e12b7711e928669c81995c2458cb4c2ce0`，之后才读取冻结成功标签。
- 非-development 发现集：23 状态，71 混合对、67 同结果对。接触分叉分别为 71/71 与 33/67；综合分叉分别为 71/71 与 60/67。
- 代理分叉分别为混合 62/71、同结果 19/67；可观察不等于可指导选择。
- 块内确认综合分叉仅混合 3/71、同结果 2/67；多数首次确认在续策略阶段。配对不是独立实验，状态等权结果见 `summary.json`。
- C/综合/代理对照（发现集）：混合 `contact_only=0, target_or_comprehensive_only=0, proxy_only=0, contact_and_proxy=62, none=0, other_overlap=9`；同结果 `contact_only=0, target_or_comprehensive_only=0, proxy_only=0, contact_and_proxy=19, none=0, other_overlap=48`。这是“确认分叉”互斥简表，重叠项保留在 `other_overlap`，完整原始字段在 `revealed_pair_analysis.csv`。
- 混合对中，仅在一支为 `proxy_established_and_maintained`、另一支不是该状态时判定方向；与成功一致 0/62。
- 全成功反例 6 对中综合差异 6/6、代理差异 4/6，块内综合确认 0/6。

## 示例

- 混合对：状态 `state_0574e83678f65144002ba242798287c9`，任务 `pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate`，候选 `candidate_4460f754e2d651a9cdc9680aabf2a849` / `candidate_4e8552ab372f37dd95d03b59da58a56d`。综合差异确认步 `67`（continuation），代理确认步 `82`（continuation）；揭盲为 A 失败、B 成功。差异是后续轨迹现象，不是 t+16 前确认的选择证据。
- 同结果对：同状态同任务 `candidate_4460f754e2d651a9cdc9680aabf2a849` / `candidate_ddc564545b554af81cff8231e28b1728` 均失败。综合差异确认步 `76`（continuation），代理在共同观测期未确认；物理差异不自动等于结果差异。

## 合理解释

`robot0_eef_pos` 是记录的 `grip_site` 世界坐标（米），不是左右指尖/指垫真值。代理只能表示目标与末端的持续共运动筛查，不能证明夹住、携带或因果失败。混合对代理率高于同结果对，但块内确认率低、方向不稳定、全成功反例误报明显，故至多作为事后物理描述。

## 未执行建议与限制

未训练、未排序、未重放、未采集、未启动 GPU、未测试成功率。若继续研究，应改写为“首段动作如何影响统一续策略下的后续响应”，而非块内携带失败解释。本候选对在状态内相关，且发现集按混合成败选择，不能代表全部 562 状态；阈值为工程筛查规则而非物理等效标准。
