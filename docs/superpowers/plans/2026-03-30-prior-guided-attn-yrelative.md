# Prior-guided Transformer Attention (y_relative) Implementation Plan

> **For agentic workers:** REQUIRED: use superpowers-style implementation; execute in current session.

**Goal:** Inject longitudinal structural prior `y_relative` into Transformer attention logits using an additive attention bias, enabling prior-guided MHSA for better generalization.

**Architecture:** Modify `TransformerEncoderBlock` to accept a per-token `y_relative` vector and construct an additive `attn_mask` (logit bias) from pairwise differences. Compute `y_relative` from patch centers in `PointDifEncoder` and pass it to each Transformer block. Keep overall model structure unchanged (encoder-only + multi-task heads).

**Tech Stack:** PyTorch `nn.MultiheadAttention(attn_mask=...)`, existing point cloud tokenization (`PointPatchEmbed`), existing configuration via `default_config.yaml`.

---

## Task 1: Implement prior-biased attention injection

**Files:**
- Modify: `unified_spine_analysis/models/unified_model.py`:
  - `TransformerEncoderBlock`
  - `PointDifEncoder`

- Modify (optional): `unified_spine_analysis/configs/default_config.yaml` to add flags/scale.

**Steps:**
- [ ] Step 1: Update `TransformerEncoderBlock.forward()` signature to accept `y_rel_seq` (shape `(B, L)` where `L=num_group+1`).
- [ ] Step 2: Build additive attention bias `B_prior[i,j] = -alpha * (|y_rel_i - y_rel_j| or squared)` and expand it to `attn_mask` with shape compatible with `MultiheadAttention`.
- [ ] Step 3: Pass `attn_mask` into `self.attn(q,k,v, attn_mask=attn_mask)` and keep residual/MLP logic unchanged.
- [ ] Step 4: In `PointDifEncoder.forward()`, compute `y_relative` for token positions using patch centers (`center[...,1]`) and sample-wise min/max from the input points.
- [ ] Step 5: Ensure CLS token has a defined `y_relative` (e.g., 0.5) so the full attention matrix is well-defined.
- [ ] Step 6: Thread `y_rel_seq` through the transformer block stack for `depth` repeats.
- [ ] Step 7: Add minimal unit check using a forward pass in `quick_test.py` or add a small assertion on the expected tensor shapes.

## Task 2: Update figure generator labels (so drawings match code)

**Files:**
- Modify: `unified_spine_analysis/figures/generate_pipeline_figure.py`:
  - Update Stage-2 label to state that `y_relative` prior is injected into attention logits (not only auxiliary operator outputs).

**Steps:**
- [ ] Step 1: Change Stage-2 label text and/or add a short annotation near Stage-2: `B_prior (from y_relative) -> MHSA logits`.
- [ ] Step 2: Ensure generated layout still fits within axes.

## Task 3: Validation

**Steps:**
- [ ] Step 1: Run a single forward pass (use existing `quick_test.py` or `quick_model_no_extra` checks) to ensure no runtime errors.
- [ ] Step 2: Run lints for the modified files via `ReadLints`.

