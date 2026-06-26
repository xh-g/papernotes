# QKV in VLA

##  Q K V 双分支调研思考
| 方法                  | 信息流                           | Q来源    | KV来源       | 计算量 |
| ------------------- | ----------------------------- | ------ | ---------- | --- |
| Early Fusion        | 双向                            | 全部     | 全部         | 最大  |
| Masked Self-Attn    | 单向可控                          | 全部     | 全部         | 大   |
| Cross-Attn          | Vision→Action                 | Action | Vision     | 小   |
| Dual Cross-Attn     | 双向                            | 双方     | 双方         | 中   |
| Self+Cross Parallel | Vision→Action + Action→Action | Action | Vision     | 中   |
| FiLM/AdaLN          | 调制                            | 无      | Vision     | 最小  |
| Prefix              | Vision→Action                 | 全部     | 全部         | 中   |
| Latent Bottleneck   | Vision→Action                 | Action | Bottleneck | 小   |
| Gated Fusion        | Vision→Action                 | Action | Vision     | 中   |
| MoE Routing         | 动态                            | Router | Router     | 可扩展 |
| Memory Retrieval    | Retrieval                     | Action | Memory     | 中   |

从未来 VLA/WAM 的发展趋势来看，我个人认为已经逐渐收敛到三条路线：

Pi0 路线：Masked Self-Attention
RDT 路线：Cross-Attention
VLA-Adapter 路线：Self-Attn + Cross-Attn Hybrid





