"""
[SOLUTION 参考解] LoRA for minGPT —— lora.py 的 5 处填空全部实现。

practice(空模板)就是带 `# your code here` 的 llm_efficiency/lora/lora.py。
验证: 把本文件内容放回 llm_efficiency/lora/lora.py 后
    PYTHONPATH=llm_efficiency pytest llm_efficiency/tests/test_lora.py -q
（本仓库已用此法验证全绿，再把 lora.py 还原成空模板供练习。）

关键点:
  · A: Kaiming uniform(a=√5);B: zeros  → 初始 BA=0,从预训练点开始。
  · forward: 未合并且 rank>0 时加 scaling·B(Ax);用 F.linear 两次。
  · eval() 合并 W += scaling·BA;train(True) 拆分 W -= scaling·BA。
  · 坑: nn.Module.eval() 内部 = self.train(False) 会派发到本类 train(),
        所以 train() 只在 mode=True 时拆分,避免 eval 路径误拆。
  · configure_optimizers(rank>0): 直接 AdamW 覆盖全部参数(非 LoRA 已被冻结)。
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from mingpt.model import CausalSelfAttention, Block, GPT


class LoRALinear(nn.Linear):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        lora_rank: int = 0,
        lora_alpha: float = 0.0,
    ) -> None:
        nn.Linear.__init__(
            self,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )

        self.lora_rank = lora_rank
        self.has_weights_merged = False
        if lora_rank > 0:
            self.lora_scaling = lora_alpha / lora_rank
            self.lora_A = nn.Parameter(
                torch.empty((lora_rank, self.in_features), device=device, dtype=dtype)
            )
            self.lora_B = nn.Parameter(
                torch.empty((self.out_features, lora_rank), device=device, dtype=dtype)
            )

            self.lora_A.requires_grad = False
            self.lora_B.requires_grad = False

            self.reset_parameters_lora()

    def reset_parameters_lora(self) -> None:
        # 重置基础 W/b,再初始化 LoRA: A=Kaiming(a=√5)(同 nn.Linear), B=0。
        nn.Linear.reset_parameters(self)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        x = nn.Linear.forward(self, input)
        # 未合并且 rank>0 时加 LoRA 修正项 scaling · B(Ax)。
        if self.lora_rank > 0 and not self.has_weights_merged:
            x = x + self.lora_scaling * F.linear(F.linear(input, self.lora_A), self.lora_B)
        return x

    def train(self, mode: bool = True) -> "LoRALinear":
        nn.Linear.train(self, mode)
        # 仅在切回训练态(mode=True)且此前已合并时,拆分: W -= scaling · B@A。
        # 注意 eval() 内部会以 mode=False 派发到本方法,故必须判 mode。
        if self.lora_rank > 0 and mode and self.has_weights_merged:
            self.weight.data -= self.lora_scaling * (self.lora_B @ self.lora_A)
            self.has_weights_merged = False
        return self

    def eval(self) -> "LoRALinear":
        nn.Linear.eval(self)
        # 切到推理态: 合并 W += scaling · B@A,之后 forward 无需额外计算。
        if self.lora_rank > 0 and not self.has_weights_merged:
            self.weight.data += self.lora_scaling * (self.lora_B @ self.lora_A)
            self.has_weights_merged = True
        return self


def get_lora_model(model: nn.Module) -> nn.Module:
    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    return model


class CausalSelfAttention_LoRA(CausalSelfAttention):
    def __init__(self, config):
        super().__init__(config)
        self.c_attn = LoRALinear(
            in_features=config.n_embd,
            out_features=3 * config.n_embd,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
        )
        self.c_proj = LoRALinear(
            in_features=config.n_embd,
            out_features=config.n_embd,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
        )


class Block_LoRA(Block):
    """an unassuming Transformer block"""

    def __init__(self, config):
        super().__init__(config)
        self.attn = CausalSelfAttention_LoRA(config)


class GPT_LoRA(GPT):
    def __init__(self, config):
        super().__init__(config)
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.embd_pdrop),
                h=nn.ModuleList([Block_LoRA(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.config = config
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def configure_optimizers(self, train_config):
        if self.config.lora_rank > 0:
            # 跳过 base GPT 的 decay/no-decay 分组(会对 LoRA 参数 AssertionError)。
            # get_lora_model 已冻结非 LoRA 参数,故只有 A/B 实际更新;但优化器仍覆盖全部参数。
            return torch.optim.AdamW(
                self.parameters(),
                lr=train_config.learning_rate,
                betas=train_config.betas,
                weight_decay=train_config.weight_decay,
            )
        else:
            return super().configure_optimizers(train_config)
