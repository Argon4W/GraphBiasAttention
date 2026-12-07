import torch

def rotate_half(x: torch.Tensor) -> torch.Tensor:
	# Get the dimension of the input.
	dim_x = x.shape[-1]

	# Split half dimensions of the input.
	x1 = x[..., : dim_x // 2] # (..., dim_x // 2)
	x2 = x[..., dim_x // 2 :] # (..., dim_x // 2)

	# Negate the second half, swap the first and second half.
	return torch.cat((-x2, x1), dim=-1)  # (..., dim_x)


def apply_rotary_position_embedding(
		q:				torch.Tensor, # (num_batch, num_head_query, num_length_query, dim_head)
		k:				torch.Tensor, # (num_batch, num_head_key_value, num_length_query, dim_head)
		cos:			torch.Tensor, # (num_batch, num_length_query, dim_rotary)
		sin:			torch.Tensor, # (num_batch, num_length_query, dim_rotary)
		idx_num_head:	int = 1
):
	# Align embeddings with Query and Key.
	cos = cos.unsqueeze(idx_num_head) # (num_batch, 1, num_length_query, dim_rotary) by default (idx_num_head = 1).
	sin = sin.unsqueeze(idx_num_head) # (num_batch, 1, num_length_query, dim_rotary) by default (idx_num_head = 1).

	# Keep half or full tensor for later concatenation
	dim_rotary = cos.shape[-1] # dim_rotary

	# Split the Query and Key for partial rotary position embedding.
	q_rotated, q_pass = q[..., : dim_rotary], q[..., dim_rotary : ] # (num_batch, num_head_query, num_length_query, dim_rotary), (num_batch, num_head_query, num_length_query, dim_head - dim_rotary)
	k_rotated, k_pass = k[..., : dim_rotary], k[..., dim_rotary : ] # (num_batch, num_head_key_value, num_length_query, dim_rotary), (num_batch, num_head_key_value, num_length_query, dim_head - dim_rotary)

	# Apply rotary embeddings on the first half or full tensor.
	q_embedded = (q_rotated * cos) + (rotate_half(q_rotated) * sin) # (num_batch, num_head_query, num_length_query, dim_rotary)
	k_embedded = (k_rotated * cos) + (rotate_half(k_rotated) * sin) # (num_batch, num_head_key_value, num_length_query, dim_rotary)

	# Concat back to full shape
	q = torch.cat([q_embedded, q_pass], dim=-1) # (num_batch, num_head_query, num_length_query, dim_head)
	k = torch.cat([k_embedded, k_pass], dim=-1) # (num_batch, num_head_key_value, num_length_query, dim_head)

	return q, k


__all__ = [
	"apply_rotary_position_embedding"
]