# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Native request/capture bounds and exact FA4 decode scratch accounting."""
import pytest

from invariant_kernel.integrations.vllm.backends.gemma4_fa4_workspace import plan_gemma4_fa4_workspace


def spec(**kwargs):
    defaults = dict(max_num_seqs=32, max_model_len=262144, page_size=32,
                    region_size=512, cudagraph_capture_sizes=[1,8,32])
    defaults.update(kwargs)
    return plan_gemma4_fa4_workspace(**defaults)


def test_observed_32_by_256k_capacity_failure_is_covered():
    result=spec()
    assert result.bytes == 538968064 == 514 * (1 << 20)
    assert result.bytes > 512 * (1 << 20)


def test_small_native_model_releases_unnecessary_fixed_scratch():
    result=spec(max_num_seqs=8,max_model_len=16384)
    assert result.bytes == 8421376
    assert result.max_requests == 8


def test_prefill_capture_tokens_are_not_decode_request_count():
    result=spec(max_num_seqs=8,cudagraph_capture_sizes=[1,2,4,8,256,1024])
    assert result.capture_request_counts == (1,2,4,8)
    assert result.bytes == spec(max_num_seqs=8,cudagraph_capture_sizes=None).bytes


def test_eager_max_requests_remains_bound_without_full_graphs():
    result=spec(max_num_seqs=32,cudagraph_capture_sizes=[])
    assert result.capture_request_counts == ()
    assert result.bytes == spec().bytes


@pytest.mark.parametrize("page",[32,64,128])
@pytest.mark.parametrize("length,regions",[(511,1),(512,1),(513,2)])
def test_model_length_and_page_tails(page,length,regions):
    result=spec(max_model_len=length,page_size=page)
    assert result.kv_capacity == (length+page-1)//page*page
    assert result.bytes == 2*regions*32*16*257*4


@pytest.mark.parametrize("bad",[
    {"max_num_seqs":0},{"max_num_seqs":True},{"max_model_len":-1},
    {"max_model_len":513.0},{"page_size":16},{"region_size":128},
    {"num_query_heads":8},{"tensor_parallel_size":2},
    {"cudagraph_capture_sizes":[0]},{"cudagraph_capture_sizes":[1.5]},
])
def test_invalid_or_expanded_contract_fails_closed(bad):
    with pytest.raises(ValueError):spec(**bad)


def test_real_builder_init_consumes_native_bounds_and_allocates_once(monkeypatch):
    """Execute the actual initializer with a CPU allocator and upstream init seam."""
    import ast
    from pathlib import Path
    import sys
    from types import SimpleNamespace

    source = Path(__file__).resolve().parents[2] / "src/invariant_kernel/integrations/vllm/backends/full.py"
    tree = ast.parse(source.read_text())
    builder = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "BatchInvariantAttentionMetadataBuilder")
    initializer = next(node for node in builder.body if isinstance(node, ast.FunctionDef)
                       and node.name == "__init__")
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=8,max_num_batched_tokens=2048),
        model_config=SimpleNamespace(max_model_len=16384),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1,2,4,8,256,2048]),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    class Base:
        def __init__(self):
            self.vllm_config=config
            self.block_size=32
            self.num_heads_q=16
            self.device="cpu"
    allocations=[]
    def allocate(size, **kwargs):
        tensor=SimpleNamespace(size=size, **kwargs)
        allocations.append(tensor)
        return tensor
    class Frontend:
        def __init__(self, device, workspace):
            self.workspace=workspace
    monkeypatch.setitem(sys.modules,"invariant_kernel.integrations.vllm.backends.gemma4_fa4",
                        SimpleNamespace(Gemma4FA4PagedAttention=Frontend))
    fake_class=ast.ClassDef(name="ActualInitializer",bases=[ast.Name(id="Base",ctx=ast.Load())],
                           keywords=[],body=[initializer],decorator_list=[])
    code=compile(ast.fix_missing_locations(ast.Module(body=[fake_class],type_ignores=[])),str(source),"exec")
    namespace={"__package__":"invariant_kernel.integrations.vllm.backends", "Base":Base,
               "GEMMA4_FULL_ATTENTION_REGION_SIZE":512,
               "torch":SimpleNamespace(empty=allocate,int32="int32",uint8="uint8")}
    exec(code,namespace)
    instance=namespace["ActualInitializer"]()
    assert [item.size for item in allocations] == [8421376]
    assert instance.fa4_workspace_spec.max_requests == 8
    assert instance.fa4_workspace_spec.capture_request_counts == (1,2,4,8)
    assert instance.fa4_workspace is allocations[0]
    assert instance.fa4_dynamic.workspace is instance.fa4_workspace
    assert instance.fa4_graph == {}
