import einops

import torch
import torch.nn as nn

from .rotary_position_embedding import apply_rotary_position_embedding


class MultiHeadAttention(nn.Module):

	def __init__(
			self,
			dim_hidden:			int,
			dim_head:			int,
			num_head_query:		int,
			num_head_key_value:	int,
			p_dropout:			float,
			eps_norm:			float,
			is_causal:			bool
	):
		super().__init__()

		# Must be divisible.
		assert num_head_query % num_head_key_value == 0

		# Scale to prevent softmax saturation.
		self.scale = dim_head ** -0.5

		# Whether to use causal attention mask when attention mask is not specified.
		self.is_causal = is_causal

		# Attention heads.
		self.num_head_query		= num_head_query
		self.num_head_key_value	= num_head_key_value

		# groups of Grouped Query Attention.
		self.num_group = num_head_query // num_head_key_value

		# Query, Key, Value projections.
		self.q_proj = nn.Linear(dim_hidden, num_head_query		* dim_head, bias = False) # (dim_hidden, num_head_query		* dim_head)
		self.k_proj = nn.Linear(dim_hidden, num_head_key_value	* dim_head, bias = False) # (dim_hidden, num_head_key_value	* dim_head)
		self.v_proj = nn.Linear(dim_hidden, num_head_key_value	* dim_head, bias = False) # (dim_hidden, num_head_key_value	* dim_head)

		# RMS Normalizations.
		self.q_norm = nn.RMSNorm(dim_head, eps = eps_norm)
		self.k_norm = nn.RMSNorm(dim_head, eps = eps_norm)

		# Attention softmax and dropout.
		self.softmax = nn.Softmax(dim = 3)
		self.dropout = nn.Dropout(p = p_dropout)

		# Output projection.
		self.o_proj = nn.Linear(num_head_query * dim_head, dim_hidden, bias = False) # (num_head_query * dim_head, dim_hidden)

	def forward(
			self,
			hidden_states:			torch.Tensor,								# (num_batch, num_length_query, dim_hidden)
			attention_mask:			torch.Tensor						| None,	# (num_batch, 1, num_length_query, num_length_key_value)
			past_key_values:		tuple[torch.Tensor, torch.Tensor]	| None,	# (num_batch, num_head_key_value, num_length_past, dim_head), (num_batch, num_head_key_value, num_length_past, dim_head)
			position_embedding:		tuple[torch.Tensor, torch.Tensor]	| None,	# (num_batch, num_length_query, dim_rotary), (num_batch, num_length_query, dim_rotary)
			return_past_key_values:	bool								| None, # Whether to return Key and Value.
	) -> tuple[
		torch.Tensor,		# attention_outputs	(num_batch, num_length_query, dim_hidden)
		torch.Tensor,		# attention_weights	(num_batch, num_head, num_length_query, num_length_key_value)
		tuple[				# past_key_values:
			torch.Tensor,	#	past_key		(num_batch, num_head_key_value, num_length_past + num_length_query, dim_head)
			torch.Tensor	#	past_value		(num_batch, num_head_key_value, num_length_past + num_length_query, dim_head)
		] | None
	]:
		# Project Query, Key, and Value.
		q = self.q_proj(hidden_states) # (num_batch, num_length_query, num_head_query		* dim_head)
		k = self.k_proj(hidden_states) # (num_batch, num_length_query, num_head_key_value	* dim_head)
		v = self.v_proj(hidden_states) # (num_batch, num_length_query, num_head_key_value	* dim_head)

		# Split head dimensions.
		q = einops.rearrange(q, 'b l (h d) -> b h l d', h = self.num_head_query)		# (num_batch, num_head_query,		num_length_query, dim_head)
		k = einops.rearrange(k, 'b l (h d) -> b h l d', h = self.num_head_key_value)	# (num_batch, num_head_key_value,	num_length_query, dim_head)
		v = einops.rearrange(v, 'b l (h d) -> b h l d', h = self.num_head_key_value)	# (num_batch, num_head_key_value,	num_length_query, dim_head)

		# Normalize Query and Key.
		q = self.q_norm(q) # (num_batch, num_head_query,		num_length_query, dim_head)
		k = self.k_norm(k) # (num_batch, num_head_key_value,	num_length_query, dim_head)

		# Apply rotary position embedding if specified.
		if position_embedding is not None:
			# Unpack rotary position embedding.
			cos, sin = position_embedding # (num_batch, num_length_query, dim_rotary), (num_batch, num_length_query, dim_rotary)

			# Make them same device.
			cos = cos.to(q.device) # (num_batch, num_length_query, dim_rotary)
			sin = sin.to(q.device) # (num_batch, num_length_query, dim_rotary)

			# Apply rotary position embeddings.
			q, k = apply_rotary_position_embedding(
				q	= q,	# (num_batch, num_head_query,		num_length_query, dim_head)
				k	= k,	# (num_batch, num_head_key_value,	num_length_query, dim_head)
				cos	= cos,	# (num_batch, num_length_query, dim_rotary)
				sin	= sin,	# (num_batch, num_length_query, dim_rotary)
			)

		# Add past Key and Value if specified.
		if past_key_values is not None:
			# Unpack past Key and Value.
			past_k, past_v = past_key_values # (num_batch, num_head_key_value, num_length_past, dim_head), (num_batch, num_head_key_value, num_length_past, dim_head)

			# Make them same device and same dtype.
			past_k = past_k.to(k) # (num_batch, num_head_key_value, num_length_past, dim_head)
			past_v = past_v.to(v) # (num_batch, num_head_key_value, num_length_past, dim_head)

			# Concat past Key and Value.
			# num_length_key_value = num_length_past + num_length_query
			now_k = torch.cat([past_k, k], dim = 2) # (num_batch, num_head_key_value, num_length_past + num_length_query, dim_head)
			now_v = torch.cat([past_v, v], dim = 2) # (num_batch, num_head_key_value, num_length_past + num_length_query, dim_head)
		else:
			# num_length_key_value = num_length_query
			now_k = k # (num_batch, num_head_key_value, num_length_query, dim_head)
			now_v = v # (num_batch, num_head_key_value, num_length_query, dim_head)

		# Repeat Key and Value.
		k = einops.repeat(now_k, "b h l d -> b (h g) l d", g = self.num_group) # (num_batch, num_head_query, num_length_key_value, dim_head)
		v = einops.repeat(now_v, "b h l d -> b (h g) l d", g = self.num_group) # (num_batch, num_head_query, num_length_key_value, dim_head)

		# Transpose Key.
		k = einops.rearrange(k, "h h l d -> b h d l") # (num_batch, num_head_query, dim_head, num_length_key_value)

		# Calculate the attention weights (raw attention scores), scale the weights to prevent softmax saturation.
		raw_attention_weights = torch.matmul(
			input = q,	# (num_batch, num_head_query, num_length_query,	dim_head)
			other = k	# (num_batch, num_head_query, dim_head,			num_length_key_value)
		) * self.scale	# (num_batch, num_head_query, num_length_query,	num_length_key_value)

		# Apply the attention mask if specified.
		if attention_mask is not None:
			raw_attention_weights = raw_attention_weights + attention_mask.to(q) # (num_batch, num_head_query, num_length_query, num_length_key_value)

		# Use float32 to prevent numerical overflow and underflow.
		attention_weights = raw_attention_weights.float()

		# Calculate the attention weights (attention scores) with dropout.
		attention_weights = self.softmax(attention_weights).to(q.dtype)	# (num_batch, num_head_query, num_length_query, num_length_key_value)
		attention_weights = self.dropout(attention_weights)				# (num_batch, num_head_query, num_length_query, num_length_key_value)

		# Calculate the attention outputs.
		attention_outputs = torch.matmul(
			input = attention_weights,	# (num_batch, num_head_query, num_length_query,		num_length_key_value)
			other = v					# (num_batch, num_head_query, num_length_key_value,	dim_head)
		)								# (num_batch, num_head_query, num_length_query,		dim_head)

		# Transpose and aggregate head dimensions for output projection.
		attention_outputs = einops.rearrange(attention_outputs, "b h l d -> b l (h d)") # (num_batch, num_length_query, num_head_query * dim_head)

		# Project Output.
		attention_outputs = self.o_proj(attention_outputs)

		# Return Key Value if specified.
		if return_past_key_values:
			return (
				attention_outputs,	# (num_batch, num_length_query, dim_hidden)
				attention_weights,	# (num_batch, num_head, num_length_query, num_length_key_value)
				(
					now_k,			# (num_batch, num_head_key_value, num_length_past + num_length_query, dim_head)
					now_v			# (num_batch, num_head_key_value, num_length_past + num_length_query, dim_head)
				)
			)

		return (
			attention_outputs, # (num_batch, num_length_query, dim_hidden)
			attention_weights, # (num_batch, num_head, num_length_query, num_length_key_value)
			None
		)