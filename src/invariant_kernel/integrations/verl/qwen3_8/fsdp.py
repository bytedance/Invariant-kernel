# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Q38 invariant providers on the successful r12 native HF/FSDP lifecycle.

The CPU-table exclusion, post-load freeze, native wrapping, checkpoint hooks
and trainable-only publication are extracted from r12. Its HF timing is not
a performance reference. No replacement sharding or optimizer is introduced.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from types import MethodType

import torch

NG = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"


def frozen(name):
    return ".ple." in name or name.startswith("model.visual.")


def freeze_parameters(module, *, reference=False):
    for name, param in module.named_parameters():
        if reference or frozen(name):
            param.requires_grad_(False)


def install_before_fsdp(model, *, max_tokens=None):
    # Capacity is shared across actor/ref and bound in the RL worker contract.
    if max_tokens is None:
        from .rl_contract import moe_token_capacity
        max_tokens = moe_token_capacity()
    from invariant_kernel.integrations.transformers.qwen3_8.attention import install_qwen38_attention_hf_forward
    from invariant_kernel.integrations.transformers.qwen3_8.gated_residual import install_qwen38_gated_residual_hf_forward
    from invariant_kernel.integrations.transformers.qwen3_8.modeling import install_qwen38_moe_hf_forward
    from invariant_kernel.integrations.transformers.qwen3_8.ple import install_qwen38_ple_hf_forward

    from invariant_kernel.integrations.transformers.qwen3_8.chunked_output import install_chunked_output
    from invariant_kernel.integrations.transformers.qwen3_8.row_metadata import install_row_metadata
    from invariant_kernel.integrations.transformers.qwen3_8.attention import _gdn_right_padded_lengths

    before = tuple((n, id(p)) for n, p in model.named_parameters())
    census = {
        "attention": install_qwen38_attention_hf_forward(model),
        "gated_residual": install_qwen38_gated_residual_hf_forward(model),
        "moe": install_qwen38_moe_hf_forward(model, max_tokens=max_tokens),
        "ple": install_qwen38_ple_hf_forward(model),
    }
    install_row_metadata(model.model.language_model, validator=_gdn_right_padded_lengths,
                         compact_masks=True)
    install_chunked_output(model)
    if before != tuple((n, id(p)) for n, p in model.named_parameters()):
        raise RuntimeError("Q38 pre-FSDP binding changed Parameters")
    freeze_parameters(model)
    model._qwen38_rl_census = census
    return census


@contextmanager
def preserve_cpu_table_sharding(model):
    from transformers.distributed import fsdp as hf_fsdp

    table = model.get_parameter(NG)
    original = hf_fsdp.fully_shard

    def shard(module, *args, **kwargs):
        targets = module if isinstance(module, (list, tuple)) else [module]
        if any(p is table for m in targets for p in m.parameters()):
            kwargs["ignored_params"] = set(kwargs.get("ignored_params") or ()) | {table}
        return original(module, *args, **kwargs)

    hf_fsdp.fully_shard = shard
    try:
        yield
    finally:
        hf_fsdp.fully_shard = original


def install_cpu_table_lifecycle(module):
    from torch.distributed.tensor import DTensor

    table_module = module.get_submodule(NG.rsplit(".", 1)[0])
    table = table_module.weight
    if (table.device.type != "cpu" or isinstance(table, DTensor)
            or table.requires_grad or table.dtype not in (torch.bfloat16, torch.float32)):
        raise RuntimeError("Q38 ngram table must remain an ordinary frozen CPU BF16/FP32 Parameter")

    storage_dtype = table.dtype

    def keep_cpu(this, fn, recurse=True):
        if this.weight.device.type != "cpu" or this.weight.dtype != storage_dtype:
            raise RuntimeError("Q38 CPU ngram placement changed")
        return this

    table_module._apply = MethodType(keep_cpu, table_module)
    if not hasattr(table_module, '_qwen38_original_lookup'):
        table_module._qwen38_original_lookup = table_module.forward
        def lookup(this, input):
            # Cast the selected CPU rows, never the 95/190 GiB table. Native HF
            # transfers this BF16 result to the token-ID device afterwards.
            return this._qwen38_original_lookup(input).to(torch.bfloat16)
        table_module.forward = MethodType(lookup, table_module)
    if getattr(module, "_qwen38_cpu_table_hooks", False):
        return

    def state_hook(m, state, prefix, metadata):
        state.pop(prefix + NG, None)

    def load_hook(m, state, prefix, metadata, strict, missing, unexpected, errors):
        state.setdefault(prefix + NG, m.get_parameter(NG))

    module.register_state_dict_post_hook(state_hook)
    module.register_load_state_dict_pre_hook(load_hook)
    module._qwen38_cpu_table_hooks = True


def published_parameters(module, device):
    """Use native r12 full_tensor/BF16 export; detach before CUDA IPC."""
    from torch.distributed.tensor import DTensor

    params = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
    if not params or any(frozen(n) for n, _ in params):
        raise RuntimeError("Q38 publication requires only trainable language Parameters")
    for name, param in params:
        value = param.detach().to(device, non_blocking=True)
        if isinstance(value, DTensor):
            value = value.full_tensor()
        yield name, value.to(torch.bfloat16)


def validate_engine(engine):
    cfg, model = engine.engine_config, engine.model_config
    if cfg.strategy != "fsdp2":
        raise RuntimeError("Q38 RL requires native FSDP2")
    if type(getattr(engine, "use_remove_padding", None)) is not bool:
        raise RuntimeError("Q38 RL requires explicit bool use_remove_padding")
    if model.use_fused_kernels or model.use_liger:
        raise RuntimeError("Q38 RL requires fused-kernels OFF and Liger OFF")
    if getattr(engine, "ulysses_sequence_parallel_size", 1) != 1:
        raise RuntimeError("Q38 RL does not admit sequence parallelism")
    from .precision import resolve_storage_dtype
    resolve_storage_dtype(cfg)
    if getattr(model, "lora_rank", 0) or getattr(model, "enable_lora", False):
        raise RuntimeError("Q38 RL preflight does not cover LoRA")


def install_qwen38_fsdp(
    *,
    contract_path: str | os.PathLike[str] | None = None,
    contract_sha256: str | None = None,
    report_dir: str | os.PathLike[str] | None = None,
    fla_source_dir: str | os.PathLike[str] | None = None,
):
    import torch.distributed as dist
    from torch.distributed.fsdp import FSDPModule
    from transformers import Qwen4ExpForConditionalGeneration
    from transformers.distributed import DistributedConfig
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine, FSDPEngineWithLMHead

    if getattr(FSDPEngine._build_module, "_qwen38_rl", False):
        return
    original_build, original_wrap = FSDPEngine._build_module, FSDPEngine._build_fsdp_module
    original_publish, original_optim = FSDPEngine.get_per_tensor_param, FSDPEngine._build_optimizer
    original_inputs = FSDPEngineWithLMHead.prepare_model_inputs

    def prepare_inputs(self, *args, **kwargs):
        inputs, output_args = original_inputs(self, *args, **kwargs)
        if getattr(getattr(self, "module", None), "_qwen38_rl", False):
            # VeRL's agent adds this patch-count field for MFU accounting.
            # Native HF and Q35 ignore it in **kwargs; it is not a model input.
            # Keep the original batch/metric metadata and all actual MM inputs.
            inputs = dict(inputs)
            inputs.pop("images_seqlens", None)
        return inputs, output_args

    class InvariantQwen38(Qwen4ExpForConditionalGeneration):
        @classmethod
        def maybe_distribute_model(cls, model, distributed_config, device_mesh):
            # The ngram embedding is excluded from FSDP sharding so every rank holds the
            # full ~205 GiB FP32 table. With 8 workers/node loading actor + ref concurrently
            # that is 8 x 205 x 2 = 3280 GiB — enough to OOM a 4 TiB node.
            # Changing the meta Parameter to BF16 here causes HF's loader to use the
            # parameter's own dtype (line 1702 of core_model_loading.py) and load the
            # ngram weight as BF16 from the mmap'd checkpoint shards, skipping the
            # FP32 intermediate entirely. Saving: 2 x 8 x 102 GiB = 1638 GiB per node.
            ng_parts = NG.split('.')
            parent = model
            for part in ng_parts[:-1]:
                parent = getattr(parent, part)
            old_ng = getattr(parent, ng_parts[-1])
            parent.register_parameter(
                ng_parts[-1],
                torch.nn.Parameter(
                    torch.empty(old_ng.shape, dtype=torch.bfloat16, device='meta'),
                    requires_grad=False,
                ),
            )
            install_before_fsdp(model)
            with preserve_cpu_table_sharding(model):
                return super().maybe_distribute_model(model, distributed_config, device_mesh)

    def build(self):
        if self.model_config.hf_config.model_type != "qwen4_exp":
            return original_build(self)
        validate_engine(self)
        from .rl_contract import verify_worker_contract
        from .worker import setup_worker
        setup_worker()
        override_cfg = getattr(self.model_config, "override_config", None) or {}
        get_ov = override_cfg.get if hasattr(override_cfg, "get") else lambda k, d=None: getattr(override_cfg, k, d)
        eff_contract_path = contract_path or get_ov("qwen38_rl_contract_path")
        eff_contract_sha256 = contract_sha256 or get_ov("qwen38_rl_contract_sha256")
        eff_report_dir = report_dir or get_ov("qwen38_rl_report_dir")
        eff_fla_source = fla_source_dir or get_ov("qwen38_fla_source_dir")
        receipt = verify_worker_contract(
            self.model_config.local_path,
            contract_path=eff_contract_path,
            contract_sha256=eff_contract_sha256,
            report_dir=eff_report_dir,
        )
        if not self.engine_config.forward_only:
            from ....kernels.gdn.fla_backward import validate_fla_backward_source
            validate_fla_backward_source(fla_source_dir=eff_fla_source)
        os.environ["LOCAL_RANK"] = str(torch.cuda.current_device())
        from .precision import resolve_storage_dtype, audit_storage
        storage_dtype = resolve_storage_dtype(self.engine_config)
        module = InvariantQwen38.from_pretrained(
            self.model_config.local_path, dtype=storage_dtype,
            config=self.model_config.hf_config, attn_implementation="eager",
            local_files_only=True, low_cpu_mem_usage=True,
            distributed_config=DistributedConfig(fsdp_size=dist.get_world_size(), fsdp_mixed_precision=True),
        )
        if not isinstance(module, FSDPModule):
            raise RuntimeError("Q38 loader did not return native FSDP2")
        # HF recreates Parameters during load; the pre-shard freeze alone is insufficient.
        freeze_parameters(module, reference=self.engine_config.forward_only)
        # The ngram table is excluded from FSDP sharding so every rank holds a full copy in
        # CPU RAM. Cast it to BF16 now, before install_cpu_table_lifecycle captures its dtype,
        # to halve its per-rank footprint (95 GiB BF16 vs 190 GiB FP32). The lookup forward
        # already casts selected rows to BF16, so training arithmetic is unchanged.
        module.get_parameter(NG).data = module.get_parameter(NG).data.to(torch.bfloat16)
        install_cpu_table_lifecycle(module)
        precision = audit_storage(module, storage_dtype)
        from invariant_kernel.integrations.transformers.qwen3_8.vision import install_qwen38_vision_hf_forward
        module._qwen38_rl_census["vision"] = install_qwen38_vision_hf_forward(module)
        module.config.use_cache = module.config.text_config.use_cache = False
        if not self.engine_config.forward_only and self.model_config.enable_gradient_checkpointing:
            from invariant_kernel.integrations.transformers.qwen3_8.qsa_config import enable_qsa_gradient_checkpointing
            enable_qsa_gradient_checkpointing(module)
        module._qwen38_rl = True
        self._autocast_dtype, self.scaler = torch.bfloat16, None
        counts = dict(rank=dist.get_rank(), world_size=dist.get_world_size(),
                      reference=bool(self.engine_config.forward_only), census=module._qwen38_rl_census, precision=precision,
                      trainable_numel=sum(p.numel() for p in module.parameters() if p.requires_grad),
                      frozen_numel=sum(p.numel() for p in module.parameters() if not p.requires_grad),
                      checkpoint_receipt=receipt, boundary="FSDP construction, execution not yet verified")
        if eff_report_dir:
            path = Path(eff_report_dir).expanduser()
            path.mkdir(parents=True, exist_ok=True)
            role = "ref" if self.engine_config.forward_only else "actor"
            (path / f"{role}-{dist.get_rank()}.json").write_text(json.dumps(counts, indent=2) + "\n")
        return module

    def wrap(self, module):
        return module if getattr(module, "_qwen38_rl", False) else original_wrap(self, module)

    def publish(self, *args, **kwargs):
        if not getattr(self.module, "_qwen38_rl", False):
            return original_publish(self, *args, **kwargs)
        if self.engine_config.forward_only:
            raise RuntimeError("Q38 reference cannot publish actor weights")
        return published_parameters(self.module, torch.cuda.current_device()), None

    def optim(self, module):
        if not getattr(module, "_qwen38_rl", False):
            return original_optim(self, module)
        from verl.workers.config.optimizer import build_optimizer
        return build_optimizer((p for p in module.parameters() if p.requires_grad), self.optimizer_config)

    build._qwen38_rl = True
    build._original_build_module = original_build
    FSDPEngine._build_module, FSDPEngine._build_fsdp_module = build, wrap
    FSDPEngine.get_per_tensor_param, FSDPEngine._build_optimizer = publish, optim
    FSDPEngineWithLMHead.prepare_model_inputs = prepare_inputs
