import torch

class HipSparseMLA(torch.autograd.Function):
    """HIP DSA path with a disabled attention sink, matching GLM's no-sink MLA."""

    @staticmethod
    def forward(ctx, q, kv, indices, scaling):
        from flash_train.torch import sparse_attn_forward
        q, kv = q.contiguous(), kv.contiguous()
        if indices.dim() == 3:
            if indices.shape[1] != 1:
                raise ValueError('HIP DSA adapter requires one KV group')
            indices = indices[:, 0]
        indices = indices.to(torch.int32).contiguous()
        sink = torch.full((q.shape[1],), -float('inf'), device=q.device, dtype=torch.float32)
        output, lse = sparse_attn_forward(q, kv, sink, indices, softmax_scale=scaling)
        ctx.save_for_backward(q, kv, output, lse, sink, indices)
        ctx.scaling = scaling
        return output, lse

    @staticmethod
    def backward(ctx, grad_output, grad_lse):
        from flash_train.torch import DSA
        q, kv, output, lse, sink, indices = ctx.saved_tensors
        result = DSA.sparse_attention_backward_wrapper(q, kv, output, grad_output.contiguous(), lse, sink, indices, softmax_scale=ctx.scaling)
        return result['dq'], result['dkv'], None, None
