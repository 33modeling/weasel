# weasel · Code and operations

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `71b26663bf`](https://github.com/33modeling/weasel/tree/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081)

Selected 30 of 30 candidate files. Links open that exact revision. This is a static analysis.

![weasel · Maintenance review](./code-atlas.svg)

## 01 · Data flow

Each site is independent. Follow the calls to check whether they share the same data.

- **Input** · `parse_args` [`scripts/train_lora_sft.py:42`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L42) · `parse_args` [`scripts/_resume_eval.py:26`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/_resume_eval.py#L26)
- **Process** · `trainer` [`scripts/train_lora_sft.py:2`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L2) · `parse_args` [`scripts/_resume_eval.py:26`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/_resume_eval.py#L26)
- **Storage** · `save_pretrained` [`scripts/train_lora_sft.py:362`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L362) · `save_pretrained` [`scripts/merge_lora.py:58`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/merge_lora.py#L58)
- **Output** · `renders` [`scripts/train_lora_sft.py:22`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L22) · `print` [`scripts/_resume_eval.py:41`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/_resume_eval.py#L41)

## 02 · Call sequence

[`scripts/train_lora_sft.py:205`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L205) · `main` · Call sites

1. [`parse_args:206`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L206)
2. [`set_seed:213`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L213)
3. [`from_pretrained:216`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L216)
4. [`exit:218`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L218)
5. [`load_records:224`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L224)
6. [`normalize_record:227`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L227)

Listed in source order. Branches, nesting and asynchronous calls can change runtime order.

## 03 · Change impact

No resolved reverse references. Check dynamic paths and external consumers separately.

## 04 · Architecture

The [structure map](./code-structure.svg) locates modules and declarations.

- **UI** · `document.getElementById` [`scripts/miniwob_report.py:328`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/miniwob_report.py#L328)

- [`main:205`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L205) → calls [`parse_args:42`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L42) · calls [`load_records:89`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L89) · calls [`normalize_record:103`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L103)
- [`main:456`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/miniwob_report.py#L456) → calls [`newest_study:40`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/miniwob_report.py#L40) · calls [`extract_episodes:119`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/miniwob_report.py#L119) · calls [`compute_stats:196`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/miniwob_report.py#L196)
- [`main:307`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/weasel/select_clean.py#L307) → calls [`load_bert_scorer:220`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/weasel/select_clean.py#L220) · calls [`iter_records:70`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/weasel/select_clean.py#L70) · calls [`walk_trajectory:163`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/weasel/select_clean.py#L163)

## 05 · Repository references

No displayable direct references in sampled code, configuration or README.

## 06 · Storage and schema

No CREATE TABLE declarations found in scope. An ORM or external database may still exist.

- **Storage** · `save_pretrained` [`scripts/train_lora_sft.py:362`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L362) · `save_pretrained` [`scripts/merge_lora.py:58`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/merge_lora.py#L58)

## 07 · Build and release

No recognized build or release configuration. See the [README](../README.md) for manual steps.

## 08 · Keeping this map current

The owner’s local updater checks new default branch commits and refreshes diagrams when inputs change. Manual edits to managed sections or a branch change stop automatic publication.

## 09 · Test evidence

0 candidate test files · 0 files directly referenced from tests. Static references do not measure execution or coverage.

Line coverage unknown. No usable coverage-summary.json at the root or in coverage/.

## 10 · Maintenance review

0 reference cycles (strongly connected groups) · 0 byte-identical file groups of at least 1 KiB.

Of 132 named Python and JS/TS functions, 5 exceed 80 lines and 12 score above 15. The heuristic adds conditionals, loops, exception branches and logical expressions to a starting value of one.

- Length · [`main:307`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/weasel/select_clean.py#L307) (161) · [`main:205`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/train_lora_sft.py#L205) (160) · [`render_html:296`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/miniwob_report.py#L296) (157)
- Branch score · [`main:307`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/weasel/select_clean.py#L307) (39) · [`main:314`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/weasel/convert_gemini.py#L314) (33) · [`compute_stats:196`](https://github.com/33modeling/weasel/blob/71b26663bf4d40bf27d3c62f4cf7701e4a3b2081/scripts/miniwob_report.py#L196) (31)
