# MPESpread 评估结果

train：MPESpread 3 agent、3 障碍物、场地面积参数 1.5；
eval：每种规模 64 条配对初始场景、确定性策略、每条 128 步。3→5 和 3→7 均为直接迁移评估。

| 训练→评估 | 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达轨迹 ↑ |
|---|---|---:|---:|---:|---:|---:|
| 3→3 | [DGPPO](../../runs/MPESpread/eval-n3-dgppo-100k-final-64.json) | -0.257 | 0.000 | 0/64 | 92.2% | 49/64 |
| 3→3 | [局部补偿版](../../runs/MPESpread/eval-n3-comp-local-w10-110k.json) | -0.161 | 0.035 | 1/64 | 96.4% | 57/64 |
| 3→5 | [DGPPO](../../runs/MPESpread/eval-n5-dgppo-100k-final-64.json) | -0.256 | 0.251 | 4/64 | 90.6% | 38/64 |
| 3→5 | [局部补偿版](../../runs/MPESpread/eval-n5-comp-local-w10-110k.json) | -0.168 | 0.197 | 4/64 | 91.6% | 40/64 |
| 3→7 | [DGPPO](../../runs/MPESpread/eval-n7-dgppo-train3-100k-seed1234-64.json) | -0.259 | 0.621 | 10/64 | 87.5% | 22/64 |
| 3→7 | [局部补偿版](../../runs/MPESpread/eval-n7-comp-local-w10-110k.json) | -0.172 | 0.456 | 12/64 | 90.4% | 27/64 |
