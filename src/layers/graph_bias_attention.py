import einops

import torch
import torch.nn as nn

from .rotary_position_embedding import apply_rotary_position_embedding


class GraphBiasAttention(nn.Module):

	def __init__(
			self,
			dim_hidden:				int,		# Dimension of input hidden states.
			dim_head:				int,		# Dimension of an attention head.
			dim_codeword:			int,		# Dimension of a codeword, typical dim_head // 4.
			num_head_attention:		int,		# Count of attention heads.
			num_head_key_value:		int,		# Count of Key and Value heads.
			length_ahead:			int | None, # Length of causal look ahead, optional.
			length_slide:			int | None,	# Length of sliding window, optional.
			temp_codeword:			float,		# Temperature of codeword softmax, typical 0.1.
			p_dropout:				float,		# Dropout probability.
			eps_norm:				float,		# Epsilon in RMS Normalizations for numerical stability.
	):
		super().__init__()

		# Must be divisible.
		assert num_head_attention % num_head_key_value == 0

		# Count of Key and Value groups.
		self.num_group = num_head_attention // num_head_key_value

		# Attention heads.
		self.num_head_attention = num_head_attention
		self.num_head_key_value = num_head_key_value

		# Softmax temperature of codeword.
		self.temp_codeword = temp_codeword

		# Causal look ahead and sliding window.
		self.length_ahead = length_ahead
		self.length_slide = length_slide

		# Scale to prevent softmax saturation.
		self.scale = dim_head ** -0.5  # 1 / sqrt(dim_hrad)

		# Gate, Query, Key, Value projections.
		self.g_proj = nn.Linear(dim_hidden, num_head_attention,				bias = False) # (dim_hidden, num_head_attention)
		self.q_proj = nn.Linear(dim_hidden, num_head_attention * dim_head,	bias = False) # (dim_hidden, num_head_attention * dim_head)
		self.k_proj = nn.Linear(dim_hidden, num_head_key_value * dim_head,	bias = False) # (dim_hidden, num_head_key_value * dim_head)
		self.v_proj = nn.Linear(dim_hidden, num_head_key_value * dim_head,	bias = False) # (dim_hidden, num_head_key_value * dim_head)

		# Init values of codebook and adjacent matrix.
		E = torch.randn(num_head_key_value, dim_codeword, dim_head)		* 0.02 # (num_head_key_value, dim_codeword, dim_head)
		A = torch.randn(num_head_key_value, dim_codeword, dim_codeword)	* 0.02 # (num_head_key_value, dim_codeword, dim_codeword)

		# Mask values of adjacent matrix.
		M = torch.eye(dim_codeword, dtype=torch.bool) # (dim_codeword, dim_codeword)

		# Codebook, adjacent matrix, and its mask.
		self.E = nn.Parameter	(E) # (num_head_key_value,	dim_codeword, dim_head)
		self.A = nn.Parameter	(A) # (num_head_key_value,	dim_codeword, dim_codeword)
		self.M = nn.Buffer		(M) # (						dim_codeword, dim_codeword)

		# RMS Normalizations.
		self.q_norm = nn.RMSNorm(dim_head, eps = eps_norm)
		self.k_norm = nn.RMSNorm(dim_head, eps = eps_norm)

		# Gate activation.
		self.act = nn.Sigmoid()

		# Softmax and dropout.
		self.softmax = nn.Softmax(dim = 3)
		self.dropout = nn.Dropout(p = p_dropout)

		# Output projection.
		self.o_proj = nn.Linear(num_head_attention * dim_head, dim_hidden, bias = False) # (num_head_attention * dim_head, dim_hidden)

	def forward(
			self,
			hidden_states:			torch.Tensor,								# (num_batch, length_query, dim_hidden)
			attention_mask:			torch.Tensor						| None,	# (num_batch, 1, length_query, length_key_value)
			past_key_values:		tuple[torch.Tensor, torch.Tensor]	| None,	# (num_batch, num_head_key_value, length_past, dim_head + dim_codeword), (num_batch, num_head_key_value, length_past, dim_head)
			position_embedding:		tuple[torch.Tensor, torch.Tensor]	| None,	# (num_batch, length_query, dim_rotary), (num_batch, length_query, dim_rotary)
			return_past_key_values:	bool								| None,	# Whether to return Key and Value.
	) -> tuple[
		torch.Tensor,		# attention_outputs	(num_batch, length_query, dim_hidden)
		torch.Tensor,		# attention_weights	(num_batch, num_head_attention, length_query, length_key_value)
		tuple[				# past_key_values:
			torch.Tensor,	#	past_key	(num_batch, num_head_key_value, length_past + length_query or length_slide, dim_head + dim_codeword)
			torch.Tensor,	#	past_value	(num_batch, num_head_key_value, length_past + length_query or length_slide, dim_head)
		] | None
	]:
		# Project Gate, Query, Key, and Value.
		g = self.g_proj(hidden_states) # (num_batch, length_query, num_head_attention)
		q = self.q_proj(hidden_states) # (num_batch, length_query, num_head_attention * dim_head)
		k = self.k_proj(hidden_states) # (num_batch, length_query, num_head_key_value * dim_head)
		v = self.v_proj(hidden_states) # (num_batch, length_query, num_head_key_value * dim_head)

		# Apply gate activation.
		g = self.act(g)

		# Align gate and split head dimensions.
		g = einops.rearrange(g, "b l h -> b h l 1")										# (num_batch, num_head_attention, length_query, 1)
		q = einops.rearrange(q, "b l (h d) -> b h l d", h = self.num_head_attention)	# (num_batch, num_head_attention, length_query, dim_head)
		k = einops.rearrange(k, "b l (h d) -> b h l d", h = self.num_head_key_value)	# (num_batch, num_head_key_value, length_query, dim_head)
		v = einops.rearrange(v, "b l (h d) -> b h l d", h = self.num_head_key_value)	# (num_batch, num_head_key_value, length_query, dim_head)

		# Normalize Query and Key.
		q = self.q_norm(q) # (num_batch, num_head_attention, length_query, dim_head)
		k = self.k_norm(k) # (num_batch, num_head_key_value, length_query, dim_head)

		# Align and transpose the codebook and adjacency matrix.
		Eq = einops.repeat		(self.E, "h c d -> (h g) d c", g = self.num_group)	# (num_head_attention, dim_head,		dim_codeword)
		Ek = einops.rearrange	(self.E, "h c d -> (h 1) d c")						# (num_head_key_value, dim_head,		dim_codeword)
		At = einops.rearrange	(self.A, "h r c -> (h 1) c r")						# (num_head_key_value, dim_codeword,	dim_codeword)

		# Clear the diagonal values of the transposed adjacency matrix.
		At = At.masked_fill(self.M, value = 0.0) # (num_head_key_value, dim_codeword, dim_codeword)

		# Get the squared L2 norm of Query, Key, and Codebook.
		cq2 = q	.square().sum(3, keepdim = True) # (num_batch,	num_head_attention, length_query,	1)
		ck2 = k	.square().sum(3, keepdim = True) # (num_batch,	num_head_key_value, length_query,	1)
		Eq2 = Eq.square().sum(1, keepdim = True) # (			num_head_attention, 1,					dim_codeword)
		Ek2 = Ek.square().sum(1, keepdim = True) # (			num_head_key_value, 1,					dim_codeword)

		# Calculate squared Euclidean distances.
		dcq = cq2 + Eq2 - 2 * torch.matmul(input = q, other = Eq) # (num_batch, num_head_attention, length_query, dim_codeword)
		dck = ck2 + Ek2 - 2 * torch.matmul(input = k, other = Ek) # (num_batch, num_head_key_value, length_query, dim_codeword)

		# Clamp distances to 0 and use float32 to numerical overflow and underflow.
		dcq = dcq.clamp_min(0.0).float() # (num_batch, num_head_attention, length_query, dim_codeword)
		dck = dck.clamp_min(0.0).float() # (num_batch, num_head_key_value, length_query, dim_codeword)

		# Calculate Query (Row Lookup) and Key (Column Lookup) codewords using negative squared Euclidean distances.
		cq = self.softmax(-dcq / self.temp_codeword).to(q.dtype) # (num_batch, num_head_attention, length_query, dim_codeword)
		ck = self.softmax(-dck / self.temp_codeword).to(k.dtype) # (num_batch, num_head_key_value, length_query, dim_codeword)

		# Pre-calculate the Key-side (Column) adjacency lookup.
		lu = torch.matmul(
			input = ck,	# (num_batch,	num_head_key_value, length_query, dim_codeword)
			other = At	# (1,			num_head_key_value, dim_codeword, dim_codeword)
		)				# (num_batch,	num_head_key_value, length_query, dim_codeword)

		# Restore the scale of lookup.
		lu = lu / self.scale # (num_batch, num_head_key_value, length_query, dim_codeword)

		# Apply rotary position embedding if specified.
		if position_embedding is not None:
			# Unpack rotary position embedding.
			cos, sin = position_embedding # (num_batch, length_query, dim_rotary), (num_batch, length_query, dim_rotary)

			# Make them same device.
			cos = cos.to(q.device) # (num_batch, length_query, dim_rotary)
			sin = sin.to(q.device) # (num_batch, length_query, dim_rotary)

			# Apply rotary position embeddings.
			q, k = apply_rotary_position_embedding(
				q	= q,	# (num_batch, num_head_attention, length_query, dim_head)
				k	= k,	# (num_batch, num_head_key_value, length_query, dim_head)
				cos	= cos,	# (num_batch, length_query, dim_rotary)
				sin	= sin	# (num_batch, length_query, dim_rotary)
			)

		# Concat the Query codewords codes with Q, Concat the lookup with Key.
		q = torch.cat([q, cq], dim = 3).contiguous() # (num_batch, num_head_attention, length_query, dim_head + dim_codeword)
		k = torch.cat([k, lu], dim = 3).contiguous() # (num_batch, num_head_key_value, length_query, dim_head + dim_codeword)

		# Add past Key and Value if specified.
		if past_key_values is not None:
			# Unpack past Key, Value.
			past_k, past_v = past_key_values # (num_batch, num_head_key_value, length_past, dim_head + dim_codeword), (num_batch, num_head_key_value, length_past, dim_head)

			# Make them same device and same dtype.
			past_k = past_k.to(k) # (num_batch, num_head_key_value, length_past, dim_head + dim_codeword)
			past_v = past_v.to(v) # (num_batch, num_head_key_value, length_past, dim_head)

			# Concat past Key and Value.
			# length_key_value = length_past + length_query
			now_k = torch.cat([past_k, k], dim = 2).contiguous() # (num_batch, num_head_key_value, length_past + length_query, dim_head + dim_codeword)
			now_v = torch.cat([past_v, v], dim = 2).contiguous() # (num_batch, num_head_key_value, length_past + length_query, dim_head)
		else:
			# length_key_value = length_query
			now_k = k # (num_batch, num_head_key_value, length_query, dim_head + dim_codeword)
			now_v = v # (num_batch, num_head_key_value, length_query, dim_head)

		# Repeat/Transpose Key and Value.
		k = einops.repeat(now_k, "b h l d -> b (h g) d l", g = self.num_group) # (num_batch, num_head_attention, dim_head + dim_codeword,	length_key_value)
		v = einops.repeat(now_v, "b h l d -> b (h g) l d", g = self.num_group) # (num_batch, num_head_attention, length_key_value,			dim_head)

		# Calculate the attention weights (raw attention scores), scale the weights to prevent softmax saturation.
		raw_attention_weights = torch.matmul(
			input = q,	# (num_batch, num_head_attention, length_query,				dim_head + dim_codeword)
			other = k	# (num_batch, num_head_attention, dim_head + dim_codeword,	length_key_value)
		) * self.scale	# (num_batch, num_head_attention, length_query,				length_key_value)

		# Create attention mask if not specified.
		if attention_mask is None:
			# Get the length of Query and Key.
			length_q = q.shape[2]  # length_query
			length_k = k.shape[3]  # length_key_value

			# Initialize boolean attention mask.
			attention_mask = torch.zeros(length_q, length_k, dtype = torch.bool, device = q.device) # (length_query, length_key_value)

			# Generate Query and Key positions.
			index_q = torch.arange(length_q, dtype = torch.long, device = q.device) + (length_k - length_q)	# (length_query)
			index_k = torch.arange(length_k, dtype = torch.long, device = k.device)							# (length_key_value)

			# Align Query and Key positions.
			index_q = einops.rearrange(index_q, "q -> q 1") # (length_query, 1)
			index_k = einops.rearrange(index_k, "k -> 1 k") # (1, length_key_value)

			# Create boolean attention mask.
			if self.length_ahead is not None: attention_mask = attention_mask | (index_k >	index_q + self.length_ahead) # (length_query, length_key_value)
			if self.length_slide is not None: attention_mask = attention_mask | (index_k <=	index_q - self.length_slide) # (length_query, length_key_value)

		# Convert boolean mask to additive mask.
		if attention_mask.dtype == torch.bool:
			attention_mask = torch.where(attention_mask, -torch.inf, 0.0) # (num_batch, num_head_attention, length_query, length_key_value)

		# Apply additive attention mask.
		raw_attention_weights = raw_attention_weights + attention_mask.to(q)

		# Use float32 to prevent numerical overflow and underflow.
		attention_weights = raw_attention_weights.float() # (num_batch, num_head_attention, length_query, length_key_value)

		# Calculate the attention weights (attention scores) with dropout.
		attention_weights = self.softmax(attention_weights).to(q)	# (num_batch, num_head_attention, length_query, length_key_value)
		attention_weights = self.dropout(attention_weights)			# (num_batch, num_head_attention, length_query, length_key_value)

		# Calculate the attention outputs and apply per-head gate.
		head_attention_outputs = torch.matmul(
			input = attention_weights,	# (num_batch, num_head_attention, length_query,		length_key_value)
			other = v					# (num_batch, num_head_attention, length_key_value,	dim_head)
		) * g							# (num_batch, num_head_attention, length_query,		dim_head)

		# Transpose and aggregate head dimensions for output projection.
		head_attention_outputs = einops.rearrange(head_attention_outputs, "b h l d -> b l (h d)") # (num_batch, length_query, num_head_attention * dim_head)

		# Project Output.
		attention_outputs = self.o_proj(head_attention_outputs) # (num_batch, length_query, dim_hidden)

		# Truncate the key and Value the sliding window size is specified.
		if self.length_slide is not None:
			now_k = now_k[:, :, -self.length_slide :, :] # (num_batch, num_head_key_value, length_slide, dim_head + dim_codeword)
			now_v = now_v[:, :, -self.length_slide :, :] # (num_batch, num_head_key_value, length_slide, dim_head + dim_codeword)

		# Return Key and Value if specified.
		if return_past_key_values:
			return (
				attention_outputs, # (num_batch, length_query, dim_hidden)
				attention_weights, # (num_batch, num_head_attention, length_query, length_key_value)
				(
					now_k,	# (num_batch, num_head_key_value, length_past + length_query or length_slide, dim_head + dim_codeword)
					now_v	# (num_batch, num_head_key_value, length_past + length_query or length_slide, dim_head)
				)
			)

		return (
			attention_outputs, # (num_batch, length_query, dim_hidden)
			attention_weights, # (num_batch, num_head_attention, length_query, length_key_value)
			None
		)